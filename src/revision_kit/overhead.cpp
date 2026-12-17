// overhead.cpp - thread-creation overhead, measured with NO real work.
//   pthread : create T threads that do nothing, then join them        (repeated 'reps' times)
//   OpenMP  : enter an empty '#pragma omp parallel' region with T threads (repeated 'reps' times)
// Also records the very first call for each thread count (OpenMP builds its thread pool then).
// usage: ./overhead [reps] [csv-file]
#include <pthread.h>
#include <omp.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void* empty_fn(void*) { return nullptr; }

static void pthread_team(int T, std::vector<pthread_t>& th) {
    for (int i = 0; i < T; i++) pthread_create(&th[i], nullptr, empty_fn, nullptr);
    for (int i = 0; i < T; i++) pthread_join(th[i], nullptr);
}

int main(int argc, char** argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 2000;
    const char* csv = argc > 2 ? argv[2] : nullptr;
    FILE* f = csv ? fopen(csv, "w") : nullptr;
    if (f) fprintf(f, "framework,threads,reps,per_team_us,first_call_us\n");
    printf("%-8s %7s %18s %16s\n", "", "threads", "per team (us)", "first call (us)");
    for (int T : {1, 2, 4, 8}) {
        std::vector<pthread_t> th(T);
        // ---- pthread ----
        double a = now(); pthread_team(T, th); double first = (now() - a) * 1e6;
        a = now();
        for (int r = 0; r < reps; r++) pthread_team(T, th);
        double per = (now() - a) / reps * 1e6;
        printf("%-8s %7d %18.1f %16.1f\n", "pthread", T, per, first);
        if (f) fprintf(f, "pthread,%d,%d,%.3f,%.3f\n", T, reps, per, first);
        // ---- OpenMP ----
        omp_set_num_threads(T);
        a = now();
        #pragma omp parallel
        { asm volatile("" ::: "memory"); }
        first = (now() - a) * 1e6;
        a = now();
        for (int r = 0; r < reps; r++) {
            #pragma omp parallel
            { asm volatile("" ::: "memory"); }
        }
        per = (now() - a) / reps * 1e6;
        printf("%-8s %7d %18.1f %16.1f\n", "openmp", T, per, first);
        if (f) fprintf(f, "openmp,%d,%d,%.3f,%.3f\n", T, reps, per, first);
    }
    if (f) fclose(f);
    return 0;
}
