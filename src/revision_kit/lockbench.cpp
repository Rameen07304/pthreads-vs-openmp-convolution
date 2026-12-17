// lockbench.cpp - cost of one lock/unlock (or one critical section) with NO real work, for the time model.
//   pthread_mutex  contended   : T threads lock the SAME mutex and increment a shared counter
//   pthread_mutex  uncontended : each thread locks its OWN mutex (padded so they do not share a cache line)
//   omp_critical   contended   : T threads enter the same named critical section
//   omp_atomic     contended   : T threads do an atomic increment (reference: no lock at all)
// Reported value: wall time / total operations (ns per operation, all threads together).
// usage: ./lockbench [ops_per_thread] [csv-file]
#include <pthread.h>
#include <omp.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static long OPS;
static pthread_mutex_t shared_m = PTHREAD_MUTEX_INITIALIZER;
static volatile long shared_counter = 0;
struct alignas(64) Own { pthread_mutex_t m; long c; };
static std::vector<Own> own;

static void* contended(void*) { for (long i = 0; i < OPS; i++) { pthread_mutex_lock(&shared_m); shared_counter = shared_counter + 1; pthread_mutex_unlock(&shared_m); } return nullptr; }
static void* uncontended(void* arg) { Own* o = (Own*)arg; for (long i = 0; i < OPS; i++) { pthread_mutex_lock(&o->m); o->c++; pthread_mutex_unlock(&o->m); } return nullptr; }

static double run_pthreads(int T, bool cont) {
    std::vector<pthread_t> th(T);
    own.assign(T, Own()); for (auto& o : own) { pthread_mutex_init(&o.m, nullptr); o.c = 0; }
    double a = now();
    for (int i = 0; i < T; i++) pthread_create(&th[i], nullptr, cont ? contended : uncontended, cont ? nullptr : &own[i]);
    for (int i = 0; i < T; i++) pthread_join(th[i], nullptr);
    return (now() - a) * 1e9 / ((double)OPS * T);
}

int main(int argc, char** argv) {
    OPS = argc > 1 ? atol(argv[1]) : 1000000;
    const char* csv = argc > 2 ? argv[2] : nullptr;
    FILE* f = csv ? fopen(csv, "w") : nullptr;
    if (f) fprintf(f, "kind,threads,ops_per_thread,ns_per_op\n");
    printf("%-26s %7s %12s\n", "kind", "threads", "ns per op");
    for (int T : {1, 2, 4, 8}) {
        double r[4];
        r[0] = run_pthreads(T, true);
        r[1] = run_pthreads(T, false);
        omp_set_num_threads(T);
        { volatile long c = 0; double a = now();
          #pragma omp parallel
          { for (long i = 0; i < OPS; i++) {
              #pragma omp critical(bench_lock)
              { c = c + 1; } } }
          r[2] = (now() - a) * 1e9 / ((double)OPS * T); }
        { long c = 0; double a = now();
          #pragma omp parallel
          { for (long i = 0; i < OPS; i++) {
              #pragma omp atomic
              c++; } }
          r[3] = (now() - a) * 1e9 / ((double)OPS * T); }
        const char* names[4] = {"pthread_mutex_contended", "pthread_mutex_uncontended", "omp_critical_contended", "omp_atomic_contended"};
        for (int k = 0; k < 4; k++) {
            printf("%-26s %7d %12.1f\n", names[k], T, r[k]);
            if (f) fprintf(f, "%s,%d,%ld,%.3f\n", names[k], T, OPS, r[k]);
        }
    }
    if (f) fclose(f);
    return 0;
}
