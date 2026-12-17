// pth.cpp - POSIX threads (pthread) version. We create, share work between, and join the threads ourselves.
//   --mode simple  : static split of the work, NO locks (each thread keeps its own partial result)
//   --mode mutex   : dynamic split - threads take the next unit of work from a shared counter and add
//                    their result to a shared total, both protected by a mutex (locked for every unit)
//   --mode combine : static split (like simple) + ONE mutex lock per thread to merge its result at the end
//                    (called "Final-lock" in the revised paper)
//   --gran images  : a unit of work = one whole image (threads work on different images)
//   --gran rows    : a unit of work = a band of rows inside one image (all threads share each image)
// Revision-kit options (all off by default, so default runs behave exactly like the original program):
//   --pin 1        : pin thread t to logical CPU t (pthread_setaffinity_np)
//   --pool 1       : --gran rows only: create the threads ONCE and reuse them with two barriers per image
//   --tlog file    : write per-thread busy time, units done and CPU placement (after the timed region)
//   --crc file     : write a CRC32 of every filtered image (verification runs only, not for timing)
#include "common.h"
#include <pthread.h>
#include <unistd.h>

static Dataset d;
static int T;                                   // number of threads
static std::string mode;
constexpr int CHUNK = 10;                       // rows per grab in mutex mode with --gran rows

static pthread_mutex_t lock_next  = PTHREAD_MUTEX_INITIALIZER;   // protects next_unit
static pthread_mutex_t lock_total = PTHREAD_MUTEX_INITIALIZER;   // protects total
static int      next_unit = 0;
static uint64_t total = 0;

struct Task { int id; uint64_t partial; };      // 'partial' is used by simple mode (no lock needed)

static bool do_pin = false, do_crc = false, do_log = false;
static int ncpu = 1;
static std::vector<uint32_t> crcs;

static void must(int rc, const char* what) { if (rc) { fprintf(stderr, "%s failed (%d)\n", what, rc); exit(1); }}
static void pin_self(int id) {
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(id % ncpu, &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}

// ---------- granularity = images ----------
static void* images_worker(void* arg) {
    Task* t = (Task*)arg;
    if (do_pin) pin_self(t->id);
    std::vector<uint8_t> out(IMG_SIZE);          // each thread has its own output buffer
    uint64_t local = 0;
    if (mode == "mutex") {
        while (true) {
            pthread_mutex_lock(&lock_next);   int i = next_unit++;   pthread_mutex_unlock(&lock_next);
            if (i >= d.n) break;
            double a = do_log ? now_sec() : 0;
            filter_rows(d.img(i), out.data(), 0, H);
            uint64_t s = image_sum(out.data());
            if (do_log) g_tlog.add(t->id, now_sec() - a);
            if (do_crc) crcs[i] = crc32_buf(out.data(), IMG_SIZE);
            pthread_mutex_lock(&lock_total);  total += s;            pthread_mutex_unlock(&lock_total);
        }
    } else {                                     // simple or combine: static block of images
        int lo = (int)((long)t->id * d.n / T), hi = (int)((long)(t->id + 1) * d.n / T);
        for (int i = lo; i < hi; i++) {
            double a = do_log ? now_sec() : 0;
            filter_rows(d.img(i), out.data(), 0, H);
            local += image_sum(out.data());
            if (do_log) g_tlog.add(t->id, now_sec() - a);
            if (do_crc) crcs[i] = crc32_buf(out.data(), IMG_SIZE);
        }
        if (mode == "simple") t->partial = local;                // no lock: main adds it after join
        else { pthread_mutex_lock(&lock_total); total += local; pthread_mutex_unlock(&lock_total); }
    }
    return nullptr;
}

// ---------- granularity = rows ----------
static int cur_img;                              // image being filtered right now
static std::vector<uint8_t> shared_out(IMG_SIZE);   // all threads write DIFFERENT rows of this buffer

static void rows_body(Task* t) {                 // the work one thread does on the current image
    const uint8_t* in = d.img(cur_img);
    uint64_t local = 0;
    if (mode == "mutex") {
        while (true) {
            pthread_mutex_lock(&lock_next);   int r = next_unit; next_unit += CHUNK;   pthread_mutex_unlock(&lock_next);
            if (r >= H) break;
            int r1 = r + CHUNK < H ? r + CHUNK : H;
            double a = do_log ? now_sec() : 0;
            filter_rows(in, shared_out.data(), r, r1);
            uint64_t s = rows_sum(shared_out.data(), r, r1);
            if (do_log) g_tlog.add(t->id, now_sec() - a);
            pthread_mutex_lock(&lock_total);  total += s;                              pthread_mutex_unlock(&lock_total);
        }
    } else {                                     // simple or combine: static band of rows
        int r0 = t->id * H / T, r1 = (t->id + 1) * H / T;
        double a = do_log ? now_sec() : 0;
        filter_rows(in, shared_out.data(), r0, r1);
        local = rows_sum(shared_out.data(), r0, r1);
        if (do_log) g_tlog.add(t->id, now_sec() - a);
        if (mode == "simple") t->partial = local;
        else { pthread_mutex_lock(&lock_total); total += local; pthread_mutex_unlock(&lock_total); }
    }
}
static void* rows_worker(void* arg) {            // original design: a new thread for every image
    Task* t = (Task*)arg;
    if (do_pin) pin_self(t->id);
    rows_body(t);
    return nullptr;
}

// --pool 1: persistent workers. Main and the T workers meet at bar_start (work begins) and bar_end (image done).
static pthread_barrier_t bar_start, bar_end;
static bool stop_pool = false;
static void* pool_worker(void* arg) {
    Task* t = (Task*)arg;
    if (do_pin) pin_self(t->id);
    while (true) {
        pthread_barrier_wait(&bar_start);
        if (stop_pool) break;
        rows_body(t);
        pthread_barrier_wait(&bar_end);
    }
    return nullptr;
}

int main(int argc, char** argv) {
    Args a = parse_args(argc, argv);
    if (!check_args(a) || !load_dataset(a.data, a.images, d)) return 1;
    T = a.threads; mode = a.mode;
    do_pin = a.pin != 0; do_crc = !a.crc.empty(); do_log = !a.tlog.empty();
    ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN); if (ncpu < 1) ncpu = 1;
    if (do_crc) crcs.assign(d.n, 0);
    g_tlog.init(T, do_log);
    g_seen_threads = T;
    const bool pool = a.pool != 0 && a.gran == "rows";

    std::vector<pthread_t> th(T);
    std::vector<Task> tasks(T);
    for (int i = 0; i < T; i++) tasks[i] = {i, 0};
    uint64_t simple_sum = 0;

    double c0 = cpu_time_sec(), t0 = now_sec();            // ---- timed region starts ----
    if (a.gran == "images") {
        for (int i = 0; i < T; i++) must(pthread_create(&th[i], nullptr, images_worker, &tasks[i]), "pthread_create");
        for (int i = 0; i < T; i++) pthread_join(th[i], nullptr);
        for (int i = 0; i < T; i++) simple_sum += tasks[i].partial;
    } else if (!pool) {
        for (cur_img = 0; cur_img < d.n; cur_img++) {      // threads are created and joined for EVERY image
            next_unit = 0;
            for (int i = 0; i < T; i++) must(pthread_create(&th[i], nullptr, rows_worker, &tasks[i]), "pthread_create");
            for (int i = 0; i < T; i++) pthread_join(th[i], nullptr);
            for (int i = 0; i < T; i++) simple_sum += tasks[i].partial;
            if (do_crc) crcs[cur_img] = crc32_buf(shared_out.data(), IMG_SIZE);
        }
    } else {                                               // thread pool: create once, two barriers per image
        pthread_barrier_init(&bar_start, nullptr, T + 1);
        pthread_barrier_init(&bar_end, nullptr, T + 1);
        for (int i = 0; i < T; i++) must(pthread_create(&th[i], nullptr, pool_worker, &tasks[i]), "pthread_create");
        for (cur_img = 0; cur_img < d.n; cur_img++) {
            next_unit = 0;
            pthread_barrier_wait(&bar_start);              // release the workers on this image
            pthread_barrier_wait(&bar_end);                // wait until every worker has finished it
            for (int i = 0; i < T; i++) simple_sum += tasks[i].partial;
            if (do_crc) crcs[cur_img] = crc32_buf(shared_out.data(), IMG_SIZE);
        }
        stop_pool = true;
        pthread_barrier_wait(&bar_start);                  // wake the workers so they can exit
        for (int i = 0; i < T; i++) pthread_join(th[i], nullptr);
    }
    double t1 = now_sec(), c1 = cpu_time_sec();            // ---- timed region ends ----

    if (do_crc) write_crc(a.crc, crcs);
    if (do_log) g_tlog.write(a.tlog);
    report("pthread", a, T, d.n, t1 - t0, c1 - c0, total + simple_sum);
    return 0;
}
