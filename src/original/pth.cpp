// pth.cpp - POSIX threads (pthread) version. We create, share work between, and join the threads ourselves.
//   --mode simple  : static split of the work, NO locks (each thread keeps its own partial result)
//   --mode mutex   : dynamic split - threads take the next unit of work from a shared counter and add
//                    their result to a shared total, both protected by a mutex (locked for every unit)
//   --mode combine : static split (like simple) + ONE mutex lock per thread to merge its result at the end
//   --gran images  : a unit of work = one whole image (threads work on different images)
//   --gran rows    : a unit of work = a band of rows inside one image (all threads share each image)
#include "common.h"
#include <pthread.h>

static Dataset d;
static int T;                                   // number of threads
static std::string mode;
constexpr int CHUNK = 10;                       // rows per grab in mutex mode with --gran rows

static pthread_mutex_t lock_next  = PTHREAD_MUTEX_INITIALIZER;   // protects next_unit
static pthread_mutex_t lock_total = PTHREAD_MUTEX_INITIALIZER;   // protects total
static int      next_unit = 0;
static uint64_t total = 0;

struct Task { int id; uint64_t partial; };      // 'partial' is used by simple mode (no lock needed)

static void must(int rc, const char* what) { if (rc) { fprintf(stderr, "%s failed (%d)\n", what, rc); exit(1); }}

// ---------- granularity = images ----------
static void* images_worker(void* arg) {
    Task* t = (Task*)arg;
    std::vector<uint8_t> out(IMG_SIZE);          // each thread has its own output buffer
    uint64_t local = 0;
    if (mode == "mutex") {
        while (true) {
            pthread_mutex_lock(&lock_next);   int i = next_unit++;   pthread_mutex_unlock(&lock_next);
            if (i >= d.n) break;
            filter_rows(d.img(i), out.data(), 0, H);
            uint64_t s = image_sum(out.data());
            pthread_mutex_lock(&lock_total);  total += s;            pthread_mutex_unlock(&lock_total);
        }
    } else {                                     // simple or combine: static block of images
        int lo = (int)((long)t->id * d.n / T), hi = (int)((long)(t->id + 1) * d.n / T);
        for (int i = lo; i < hi; i++) {
            filter_rows(d.img(i), out.data(), 0, H);
            local += image_sum(out.data());
        }
        if (mode == "simple") t->partial = local;                // no lock: main adds it after join
        else { pthread_mutex_lock(&lock_total); total += local; pthread_mutex_unlock(&lock_total); }
    }
    return nullptr;
}

// ---------- granularity = rows ----------
static int cur_img;                              // image being filtered right now
static std::vector<uint8_t> shared_out(IMG_SIZE);   // all threads write DIFFERENT rows of this buffer

static void* rows_worker(void* arg) {
    Task* t = (Task*)arg;
    const uint8_t* in = d.img(cur_img);
    uint64_t local = 0;
    if (mode == "mutex") {
        while (true) {
            pthread_mutex_lock(&lock_next);   int r = next_unit; next_unit += CHUNK;   pthread_mutex_unlock(&lock_next);
            if (r >= H) break;
            int r1 = r + CHUNK < H ? r + CHUNK : H;
            filter_rows(in, shared_out.data(), r, r1);
            uint64_t s = rows_sum(shared_out.data(), r, r1);
            pthread_mutex_lock(&lock_total);  total += s;                              pthread_mutex_unlock(&lock_total);
        }
    } else {                                     // simple or combine: static band of rows
        int r0 = t->id * H / T, r1 = (t->id + 1) * H / T;
        filter_rows(in, shared_out.data(), r0, r1);
        local = rows_sum(shared_out.data(), r0, r1);
        if (mode == "simple") t->partial = local;
        else { pthread_mutex_lock(&lock_total); total += local; pthread_mutex_unlock(&lock_total); }
    }
    return nullptr;
}

int main(int argc, char** argv) {
    Args a = parse_args(argc, argv);
    if (!check_args(a) || !load_dataset(a.data, a.images, d)) return 1;
    T = a.threads; mode = a.mode;

    std::vector<pthread_t> th(T);
    std::vector<Task> tasks(T);
    for (int i = 0; i < T; i++) tasks[i] = {i, 0};
    uint64_t simple_sum = 0;

    double c0 = cpu_time_sec(), t0 = now_sec();            // ---- timed region starts ----
    if (a.gran == "images") {
        for (int i = 0; i < T; i++) must(pthread_create(&th[i], nullptr, images_worker, &tasks[i]), "pthread_create");
        for (int i = 0; i < T; i++) pthread_join(th[i], nullptr);
        for (int i = 0; i < T; i++) simple_sum += tasks[i].partial;
    } else {
        for (cur_img = 0; cur_img < d.n; cur_img++) {      // threads are created and joined for EVERY image
            next_unit = 0;
            for (int i = 0; i < T; i++) must(pthread_create(&th[i], nullptr, rows_worker, &tasks[i]), "pthread_create");
            for (int i = 0; i < T; i++) pthread_join(th[i], nullptr);
            for (int i = 0; i < T; i++) simple_sum += tasks[i].partial;
        }
    }
    double t1 = now_sec(), c1 = cpu_time_sec();            // ---- timed region ends ----

    report("pthread", a, T, d.n, t1 - t0, c1 - c0, total + simple_sum);
    return 0;
}
