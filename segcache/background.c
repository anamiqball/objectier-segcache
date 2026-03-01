#include "background.h"
#include "item.h"
#include "seg.h"
#include "ttlbucket.h"

#include "cc_debug.h"
#include "time/cc_wheel.h"
#include "time/cc_timer.h"

#include <pthread.h>
#include <sysexits.h>
#include <time.h>
#include <stdio.h>
#include <inttypes.h>
#include <stddef.h>   /* size_t */
#include <string.h>   /* memset */
#include <unistd.h>   /* usleep */

/* --- Hashtable scan view ------------------------------------------------- */

typedef struct {
    unsigned valid;
    unsigned seg_id;
    unsigned value_bytes;
    unsigned freq;           /* ASFC-like frequency (masked by scanner)     */
    unsigned offset_bytes;   /* offset within segment in bytes              */
} ht_entry_view_t;

typedef void (*ht_visit_fn)(const ht_entry_view_t *e, void *arg);

size_t hashtable_bucket_count(void);
size_t hashtable_scan_bucket_range(size_t b_lo, size_t b_hi,
                                   ht_visit_fn cb, void *arg);

/* --- Globals from elsewhere ---------------------------------------------- */

extern volatile bool        stop;
extern volatile proc_time_i flush_at;
extern pthread_t            bg_tid;
extern struct ttl_bucket    ttl_buckets[MAX_N_TTL_BUCKET];

/* --- Constants / knobs --------------------------------------------------- */

#define HEAT_DECAY_EVERY_SEC 60
#define HEAT_DUMP_EVERY_SEC  600

/* We still use ASFC to pick hot segments, but only once per epoch now.     */
#define PAGE_SHIFT            12              /* 4 KiB pages               */
#define PAGE_SIZE             (1u << PAGE_SHIFT)
#define TOPK_FOR_PAGE         3               /* take top-3 segs per epoch */
#define PAGECSV_PATH          "/mydata/traces/page_asfc_topK_epoch.csv"
#define HOTSUMMARY_PATH       "/mydata/traces/hot_summary_epoch.csv"

/*
 * Epoch length for the per-item hot_meta counters.
 * This should match the value used in item.h (ITEM_HOT_EPOCH_LEN_SEC).
 */
#ifndef ITEM_HOT_EPOCH_LEN_SEC
#define ITEM_HOT_EPOCH_LEN_SEC 180
#endif

#define PAGE_SCAN_INTERVAL_SEC    150

/* epoch_num we last observed (monotonic, NOT masked) */
static uint32_t g_last_epoch_num = 0;


static inline uint32_t
epoch_from_ts(proc_time_i ts)
{
    /* Integer division: 0..(L-1) -> 0, L..(2L-1) -> 1, etc. */
    return (uint32_t)(ts / ITEM_HOT_EPOCH_LEN_SEC);
}


/* ---------------- Sampling-based CDF of item hits (per epoch) ---------------- */

#define HIT_SAMPLE_N 1024   /* start small; even 128 works */

static FILE *g_hit_sample_out = NULL;
static uint32_t g_rng = 0x12345678u;

static inline uint32_t
rng_next_u32(void)
{
    /* xorshift32 */
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

typedef struct hit_sample_state {
    uint16_t epoch_id;
    uint16_t *arr;
    int cap;
    int n;
} hit_sample_state_t;

static void
hit_sample_visit(const item_visit_data_t *data, void *arg)
{
    hit_sample_state_t *st = (hit_sample_state_t *)arg;
    if (st->n >= st->cap) {
        return;
    }

    /* Reconstruct item pointer from (seg_id, offset_bytes) */
    uint8_t *seg_base = heap.base + (size_t)data->seg_id * heap.seg_size;
    struct item *it = (struct item *)(seg_base + (size_t)data->offset_bytes);

    uint16_t h = item_hot_hits_in_epoch(it, st->epoch_id);
    st->arr[st->n++] = h;
}

static int
cmp_u16(const void *a, const void *b)
{
    uint16_t x = *(const uint16_t *)a;
    uint16_t y = *(const uint16_t *)b;
    return (x > y) - (x < y);
}

static inline uint16_t
quantile_u16(const uint16_t *sorted, int n, double q)
{
    if (n <= 0) return 0;
    if (q <= 0.0) return sorted[0];
    if (q >= 1.0) return sorted[n - 1];
    int idx = (int)((n - 1) * q);
    if (idx < 0) idx = 0;
    if (idx >= n) idx = n - 1;
    return sorted[idx];
}

/* Sample items by scanning buckets starting at a random bucket */
static int
sample_epoch_hits(uint16_t epoch_id, int nsamples, uint16_t *out)
{
    hit_sample_state_t st = {
        .epoch_id = epoch_id,
        .arr = out,
        .cap = nsamples,
        .n = 0
    };

    size_t start = (size_t)(rng_next_u32() % (uint32_t)g_nbuckets);

    /* Walk buckets until we collect enough (wrap around). */
    for (size_t i = 0; i < g_nbuckets && st.n < st.cap; i++) {
        size_t b = (start + i) % g_nbuckets;
        hashtable_scan_bucket_range(b, b + 1, hit_sample_visit, &st);
    }

    return st.n;
}

static void
dump_epoch_hit_percentiles(proc_time_i end_ts)
{
    if (!g_hit_sample_out) {
        g_hit_sample_out = fopen("/mydata/traces/hit_cdf_samples.csv", "w");
        if (g_hit_sample_out) {
            fprintf(g_hit_sample_out,
                    "end_ts,epoch_id,nsamples,p50,p75,p90,p95,p99,max\n");
            fflush(g_hit_sample_out);
        }
    }
    if (!g_hit_sample_out) return;

    uint16_t epoch_id = epoch_from_time(end_ts);

    uint16_t buf[HIT_SAMPLE_N];
    int n = sample_epoch_hits(epoch_id, HIT_SAMPLE_N, buf);
    if (n <= 0) return;

    qsort(buf, (size_t)n, sizeof(uint16_t), cmp_u16);

    uint16_t p50 = quantile_u16(buf, n, 0.50);
    uint16_t p75 = quantile_u16(buf, n, 0.75);
    uint16_t p90 = quantile_u16(buf, n, 0.90);
    uint16_t p95 = quantile_u16(buf, n, 0.95);
    uint16_t p99 = quantile_u16(buf, n, 0.99);
    uint16_t mx  = buf[n - 1];

    fprintf(g_hit_sample_out, "%u,%u,%d,%u,%u,%u,%u,%u,%u\n",
            (unsigned)end_ts, (unsigned)epoch_id, n,
            p50, p75, p90, p95, p99, mx);
    fflush(g_hit_sample_out);
}



/* --- TTL expiry logic (unchanged) ---------------------------------------- */

static void
check_seg_expire(void)
{
    rstatus_i   status;
    struct seg  *seg;
    int32_t     seg_id, next_seg_id;

    for (int i = 0; i < MAX_N_TTL_BUCKET; i++) {
        seg_id = ttl_buckets[i].first_seg_id;
        if (seg_id == -1) {
            /* no object of this TTL */
            continue;
        }

        seg = &heap.segs[seg_id];

        /* curr_sec - 2 to avoid a slow client still writing to the expiring seg */
        while (seg->create_at + seg->ttl < time_proc_sec() - 2 ||
               seg->create_at < flush_at) {
            log_debug("expire seg %"PRId32", create at %"PRId32", ttl %"PRId32
                      ", flushed at %"PRId32,
                      seg_id, seg->create_at, seg->ttl, flush_at);

            next_seg_id = seg->next_seg_id;

            status = expire_seg(seg_id);
            if (status != CC_OK) {
                log_error("error removing expired seg %d", seg_id);
            }

            if (next_seg_id == -1) {
                break;
            }

            seg_id = next_seg_id;
            seg    = &heap.segs[seg_id];
        }
    }
}

/* --- Per-segment ASFC accumulator (for picking hot segments) ------------- */

typedef struct {
    unsigned long long total_bytes;
    unsigned long long item_count;
    unsigned long long sum_asfc;
    double             sum_asfc_over_bytes;
    /* fine-grained ASFC bins, still useful for segment-level analysis       */
    unsigned long long bin0, bin1, bin2_3, bin4_7, bin8_15;
    unsigned long long bin16_31, bin32_63, bin64_127, bin128_255;
} seg_stat_t;

/* --- Per-page stats, now based on per-item epoch hits -------------------- */

typedef struct {
    unsigned long long item_count;
    unsigned long long total_bytes;
    unsigned long long sum_hits;       /* sum of per-item hits in this epoch */

    /* Binned *counts* by per-epoch hits */
    unsigned long long bin0_cnt;       /* hits == 0                         */
    unsigned long long bin1_cnt;       /* hits == 1                         */
    unsigned long long bin2_3_cnt;     /* hits  2–3                         */
    unsigned long long bin4_7_cnt;     /* hits  4–7                         */
    unsigned long long bin8_15_cnt;    /* hits  8–15                        */
    unsigned long long bin16p_cnt;     /* hits >=16                         */

    /* Binned *bytes* (value_bytes) by per-epoch hits */
    unsigned long long bin0_bytes;
    unsigned long long bin1_bytes;
    unsigned long long bin2_3_bytes;
    unsigned long long bin4_7_bytes;
    unsigned long long bin8_15_bytes;
    unsigned long long bin16p_bytes;
} page_stat_t;

typedef struct {
    int             seg_id;
    uint32_t        n_pages;
    page_stat_t    *pages;     /* length = n_pages */
} seg_page_acc_t;

/* --- Global ASFC state --------------------------------------------------- */

static FILE        *g_asfc_out     = NULL;
static size_t       g_nbuckets     = 0;
static size_t       g_nsegs        = 0;
static seg_stat_t  *g_acc          = NULL;
static proc_time_i  g_epoch_start  = 0;   /* wall time of last epoch scan */

/* reset per-segment ASFC accumulators */
static inline void
asfc_reset_acc(void)
{
    if (g_acc) {
        memset(g_acc, 0, sizeof(seg_stat_t) * g_nsegs);
    }
}

/* pick top-K segments by total ASFC within this snapshot */
static int
pick_topk_segments_by_total_asfc(int *out_ids, int k)
{
    int picked = 0;

    for (int t = 0; t < k; t++) {
        unsigned long long best_asfc = 0;
        int                best_id   = -1;

        for (size_t i = 0; i < g_nsegs; i++) {
            int already = 0;
            for (int j = 0; j < picked; j++) {
                if (out_ids[j] == (int)i) {
                    already = 1;
                    break;
                }
            }
            if (already) {
                continue;
            }

            if (g_acc[i].sum_asfc > best_asfc) {
                best_asfc = g_acc[i].sum_asfc;
                best_id   = (int)i;
            }
        }

        if (best_id < 0) {
            break;
        }
        out_ids[picked++] = best_id;
    }

    return picked;
}

/* --- Helpers for page-pass ----------------------------------------------- */

static int
build_topk_page_acc(seg_page_acc_t *acc, const int *seg_ids, int k)
{
    uint32_t pages_per_seg = (uint32_t)(heap.seg_size >> PAGE_SHIFT);

    for (int i = 0; i < k; i++) {
        acc[i].seg_id  = seg_ids[i];
        acc[i].n_pages = pages_per_seg;
        acc[i].pages   = (page_stat_t *)calloc(pages_per_seg, sizeof(page_stat_t));
        if (!acc[i].pages) {
            return i;  /* allocated i arrays successfully */
        }
    }
    return k;
}

typedef struct {
    seg_page_acc_t *acc;     /* array len = k */
    int             k;
    uint8_t         epoch_id;/* logical epoch index for this pass */
} page_pass_ctx_t;

static inline int
idx_of_seg(seg_page_acc_t *acc, int k, unsigned seg_id)
{
    for (int i = 0; i < k; i++) {
        if ((unsigned)acc[i].seg_id == seg_id) {
            return i;
        }
    }
    return -1;
}

/* compute epoch id from a given wall-clock timestamp (seconds) */
static inline uint8_t
epoch_from_time(proc_time_i ts)
{
    uint32_t idx = (uint32_t)(ts / ITEM_HOT_EPOCH_LEN_SEC);
    return (uint16_t)(idx & ITEM_HOT_EPOCH_MASK);
}

/* --- Page-pass: now based on per-item epoch hits ------------------------- */

static void
page_pass_visit(const ht_entry_view_t *e, void *arg)
{
    if (!e || !e->valid || e->value_bytes == 0) {
        return;
    }

    page_pass_ctx_t *ctx = (page_pass_ctx_t *)arg;
    int              si  = idx_of_seg(ctx->acc, ctx->k, e->seg_id);

    if (si < 0) {
        return;     /* we only care about the chosen top-K segments */
    }

    seg_page_acc_t *sa = &ctx->acc[si];

    /* which page within this segment? */
    uint32_t page_idx = e->offset_bytes >> PAGE_SHIFT;
    if (page_idx >= sa->n_pages) {
        page_idx = sa->n_pages - 1;    /* safety clamp */
    }

    page_stat_t *p = &sa->pages[page_idx];

    /* resolve item pointer from seg_id + offset_bytes */
    struct item *it = (struct item *)(heap.base +
                                      heap.seg_size * e->seg_id +
                                      e->offset_bytes);

    /* per-epoch hits from hot_meta; 0 if epoch mismatched */
    uint16_t hits = item_hot_hits_in_epoch(it, ctx->epoch_id);

    p->item_count++;
    p->total_bytes += e->value_bytes;
    p->sum_hits    += hits;

    /* bin by hits (not ASFC) */
    if (hits == 0) {
        p->bin0_cnt++;
        p->bin0_bytes += e->value_bytes;
    } else if (hits == 1) {
        p->bin1_cnt++;
        p->bin1_bytes += e->value_bytes;
    } else if (hits <= 3) {
        p->bin2_3_cnt++;
        p->bin2_3_bytes += e->value_bytes;
    } else if (hits <= 7) {
        p->bin4_7_cnt++;
        p->bin4_7_bytes += e->value_bytes;
    } else if (hits <= 15) {
        p->bin8_15_cnt++;
        p->bin8_15_bytes += e->value_bytes;
    } else {    /* hits >= 16 */
        p->bin16p_cnt++;
        p->bin16p_bytes += e->value_bytes;
    }
}

/*
 * Run one page-level epoch for the chosen top-K segments.
 * Uses per-item hot_meta hits in the current epoch to build page histograms.
 */
static void
run_page_epoch_for_topk(const int *seg_ids, int k, proc_time_i ts_now)
{
    if (k <= 0) {
        return;
    }

    seg_page_acc_t *acc = (seg_page_acc_t *)calloc(k, sizeof(seg_page_acc_t));
    if (!acc) {
        return;
    }

    int ok = build_topk_page_acc(acc, seg_ids, k);
    if (ok != k) {
        for (int i = 0; i < ok; i++) {
            free(acc[i].pages);
        }
        free(acc);
        return;
    }

    page_pass_ctx_t ctx;
    ctx.acc      = acc;
    ctx.k        = k;
    ctx.epoch_id = epoch_from_time(ts_now);

    /* second full table scan, focused on these segments but using hits */
    hashtable_scan_bucket_range(0, g_nbuckets, page_pass_visit, &ctx);

    /* --- dump per-page CSV (append mode) -------------------------------- */
    FILE *pf = fopen(PAGECSV_PATH, "a");
    if (pf) {
        static int header_done = 0;
        if (!header_done) {
            fprintf(pf,
                    "ts,seg_id,epoch_num,page_idx,page_start_off,"
                    "item_count,total_bytes,sum_hits,"
                    "bin0_cnt,bin1_cnt,bin2_3_cnt,bin4_7_cnt,bin8_15_cnt,bin16p_cnt,"
                    "bin0_bytes,bin1_bytes,bin2_3_bytes,bin4_7_bytes,bin8_15_bytes,bin16p_bytes\n");
            header_done = 1;
        }

        uint32_t epoch_num = epoch_from_ts(ts_now);

        for (int i = 0; i < k; i++) {
            for (uint32_t pidx = 0; pidx < acc[i].n_pages; pidx++) {
                page_stat_t *st = &acc[i].pages[pidx];
                if (!st->item_count) {
                    continue;
                }

                uint64_t page_off = ((uint64_t)pidx) << PAGE_SHIFT;

                fprintf(pf,
                        "%" PRIi64 ",%d,%u,%u,%" PRIu64 ","
                        "%llu,%llu,%llu,"
                        "%llu,%llu,%llu,%llu,%llu,%llu,"
                        "%llu,%llu,%llu,%llu,%llu,%llu\n",
                        (int64_t)ts_now,                 /* ts */
                        acc[i].seg_id,                  /* seg_id */
                        epoch_num,                      /* epoch_num */
                        pidx,                           /* page_idx */
                        page_off,                       /* page_start_off */
                        st->item_count,
                        st->total_bytes,
                        st->sum_hits,
                        st->bin0_cnt,
                        st->bin1_cnt,
                        st->bin2_3_cnt,
                        st->bin4_7_cnt,
                        st->bin8_15_cnt,
                        st->bin16p_cnt,
                        st->bin0_bytes,
                        st->bin1_bytes,
                        st->bin2_3_bytes,
                        st->bin4_7_bytes,
                        st->bin8_15_bytes,
                        st->bin16p_bytes);
            }
        }

        fclose(pf);
    }

    /* --- simple epoch-level hotness summary ----------------------------- */
    {
        FILE *sf = fopen(HOTSUMMARY_PATH, "a");
        if (sf) {
            static int summary_header_done = 0;
            if (!summary_header_done) {
                fprintf(sf,
                        "ts,epoch_num,"
                        "total_bytes,bytes_ge1,bytes_ge4,bytes_ge8,bytes_ge16,"
                        "frac_ge1,frac_ge4,frac_ge8,frac_ge16\n");
                summary_header_done = 1;
            }

            uint64_t total_bytes  = 0;
            uint64_t bytes_ge1    = 0;
            uint64_t bytes_ge4    = 0;
            uint64_t bytes_ge8    = 0;
            uint64_t bytes_ge16   = 0;

            for (int i = 0; i < k; i++) {
                for (uint32_t pidx = 0; pidx < acc[i].n_pages; pidx++) {
                    page_stat_t *st = &acc[i].pages[pidx];
                    if (!st->item_count || st->total_bytes == 0) {
                        continue;
                    }

                    total_bytes += st->total_bytes;

                    /* bytes with >= 1 hit = all non-zero-hit bytes */
                    uint64_t page_bytes_ge1 =
                        st->total_bytes - st->bin0_bytes;

                    uint64_t page_bytes_ge4 =
                        st->bin4_7_bytes + st->bin8_15_bytes + st->bin16p_bytes;

                    uint64_t page_bytes_ge8 =
                        st->bin8_15_bytes + st->bin16p_bytes;

                    uint64_t page_bytes_ge16 =
                        st->bin16p_bytes;

                    bytes_ge1  += page_bytes_ge1;
                    bytes_ge4  += page_bytes_ge4;
                    bytes_ge8  += page_bytes_ge8;
                    bytes_ge16 += page_bytes_ge16;
                }
            }

            double frac_ge1  = 0.0;
            double frac_ge4  = 0.0;
            double frac_ge8  = 0.0;
            double frac_ge16 = 0.0;

            if (total_bytes > 0) {
                frac_ge1  = (double)bytes_ge1  / (double)total_bytes;
                frac_ge4  = (double)bytes_ge4  / (double)total_bytes;
                frac_ge8  = (double)bytes_ge8  / (double)total_bytes;
                frac_ge16 = (double)bytes_ge16 / (double)total_bytes;
            }

            uint32_t epoch_num = epoch_from_ts(ts_now);

            fprintf(sf,
                    "%" PRIi64 ",%u,"
                    "%llu,%llu,%llu,%llu,%llu,"
                    "%.9f,%.9f,%.9f,%.9f\n",
                    (int64_t)ts_now,
                    epoch_num,
                    (unsigned long long)total_bytes,
                    (unsigned long long)bytes_ge1,
                    (unsigned long long)bytes_ge4,
                    (unsigned long long)bytes_ge8,
                    (unsigned long long)bytes_ge16,
                    frac_ge1, frac_ge4, frac_ge8, frac_ge16);

            fclose(sf);
        }
    }

    /* free per-page accumulators */
    for (int i = 0; i < k; i++) {
        free(acc[i].pages);
    }
    free(acc);
}

/* --- ASFC visit: still used to pick hot segments ------------------------- */

static void
asfc_visit_entry(const ht_entry_view_t *e, void *arg)
{
    (void)arg;

    if (!e || !e->valid || e->value_bytes == 0 || e->seg_id >= g_nsegs) {
        return;
    }

    seg_stat_t *s = &g_acc[e->seg_id];

    s->item_count++;
    s->total_bytes += e->value_bytes;
    s->sum_asfc    += e->freq;

    unsigned f = e->freq;

    if (f == 0) {
        s->bin0++;
    } else if (f == 1) {
        s->bin1++;
    } else if (f <= 3) {
        s->bin2_3++;
    } else if (f <= 7) {
        s->bin4_7++;
    } else if (f <= 15) {
        s->bin8_15++;
    } else if (f <= 31) {
        s->bin16_31++;
    } else if (f <= 63) {
        s->bin32_63++;
    } else if (f <= 127) {
        s->bin64_127++;
    } else {
        s->bin128_255++;
    }
}

/* dump per-segment ASFC snapshot (unchanged semantics) */
static void
asfc_dump_epoch_csv(proc_time_i ts_now)
{
    if (!g_asfc_out) {
        return;
    }

    static int header_written = 0;
    if (!header_written) {
        fprintf(g_asfc_out,
                "ts,seg_id,item_count,total_bytes,sum_asfc,temp,seg_age_sec,"
                "bin0,bin1,bin2_3,bin4_7,bin8_15,bin16_31,bin32_63,bin64_127,bin128_255\n");
        header_written = 1;
    }

    for (size_t i = 0; i < g_nsegs; i++) {
        seg_stat_t *s = &g_acc[i];
        if (!s->item_count) {
            continue;
        }

        double temp = s->total_bytes
                      ? (double)s->sum_asfc / (double)s->total_bytes
                      : 0.0;

        uint32_t create_at = heap.segs[i].create_at;
        uint32_t seg_age   = (ts_now > create_at)
                             ? (uint32_t)(ts_now - create_at)
                             : 0u;

        fprintf(g_asfc_out,
                "%" PRIi64 ",%zu,%llu,%llu,%llu,%.9f,%u,"
                "%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n",
                (int64_t)ts_now, i,
                s->item_count, s->total_bytes, s->sum_asfc, temp, seg_age,
                s->bin0, s->bin1, s->bin2_3, s->bin4_7, s->bin8_15,
                s->bin16_31, s->bin32_63, s->bin64_127, s->bin128_255);
    }

    fflush(g_asfc_out);
}

/* --- Background thread main ---------------------------------------------- */

static void *
background_main(void *data)
{
    (void)data;

#ifdef __APPLE__
    pthread_setname_np("segBg");
#else
    pthread_setname_np(pthread_self(), "segBg");
#endif

    log_info("Segcache background thread started");

    if (!g_asfc_out) {
        g_asfc_out = fopen("/mydata/traces/seg_asfc_timeseries.csv", "w");

        g_nbuckets = hashtable_bucket_count();
        g_nsegs    = heap.max_nseg;
        g_acc      = (seg_stat_t *)calloc(g_nsegs, sizeof(seg_stat_t));
        asfc_reset_acc();

        g_last_epoch_num = epoch_from_ts(time_proc_sec());

        log_info("ASFC sampler init: nbuckets=%zu nsegs=%zu epoch_len=%d",
                 g_nbuckets, g_nsegs, ITEM_HOT_EPOCH_LEN_SEC);
    }

    while (!stop) {
        /* 1) keep original expiration behavior */
        check_seg_expire();

        /* 2) epoch gating */
        proc_time_i now = time_proc_sec();

        if (g_acc && g_asfc_out) {
            uint32_t epoch_now = epoch_from_ts(now);

            /* Run once when we enter a new epoch */
            if (epoch_now != g_last_epoch_num) {

                /* If time jumps backwards, just resync */
                if (epoch_now < g_last_epoch_num) {
                    g_last_epoch_num = epoch_now;
                } else {
                    /* Snapshot the epoch that JUST ended */
                    proc_time_i end_ts =
                        (proc_time_i)epoch_now * ITEM_HOT_EPOCH_LEN_SEC - 1;
                    if (end_ts < 0) end_ts = 0;

                    dump_epoch_hit_percentiles(end_ts);
		    
		    /* --- segment-level ASFC snapshot --- */
                    asfc_reset_acc();
                    hashtable_scan_bucket_range(0, g_nbuckets,
                                                asfc_visit_entry, NULL);
                    asfc_dump_epoch_csv(end_ts);

                    /* --- top-K segs by ASFC, then page-pass by hits --- */
                    int top_ids[TOPK_FOR_PAGE] = { -1, -1, -1 };
                    int k = pick_topk_segments_by_total_asfc(top_ids, TOPK_FOR_PAGE);
                    run_page_epoch_for_topk(top_ids, k, end_ts);

                    /* reset for next epoch */
                    asfc_reset_acc();
                    g_last_epoch_num = epoch_now;
                }
            }
        }

        /* 3) brief sleep so we don't spin-burn a core */
        usleep(15000); /* ~15 ms */
    }

    log_info("seg background thread stopped");
    return NULL;
}

void
start_background_thread(void *arg)
{
    int ret = pthread_create(&bg_tid, NULL, background_main, arg);
    if (ret != 0) {
        log_crit("pthread create failed for background thread: %s",
                 strerror(ret));
        exit(EX_OSERR);
    }
}

