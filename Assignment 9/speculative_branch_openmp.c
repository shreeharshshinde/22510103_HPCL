// speculative_branch_openmp.c
// Compile: gcc -O3 -fopenmp speculative_branch_openmp.c -o speculative_branch_openmp
// Usage: ./speculative_branch_openmp x num_threads iterations
//   x: input value (double), if x>0 choose sqrt branch else log branch
//   iterations: work scale multiplier (e.g., 200000000)

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

double heavy_sqrt_work(double x, long long iters) {
    double acc = 0.0;
    for (long long i = 0; i < iters; ++i) {
        acc += sqrt(x + 1.0 + (i % 100) * 1e-6);
    }
    return acc;
}

double heavy_log_work(double x, long long iters) {
    double acc = 0.0;
    double ax = fabs(x);
    for (long long i = 0; i < iters; ++i) {
        acc += log(ax + 1.0 + (i % 100) * 1e-6);
    }
    return acc;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        printf("Usage: %s x num_threads iters_per_task\n", argv[0]);
        return 1;
    }
    double x = atof(argv[1]);
    int num_threads = atoi(argv[2]);
    long long iters = atoll(argv[3]);
    omp_set_num_threads(num_threads);

    // Sequential baseline:
    double t0 = omp_get_wtime();
    double seq_res;
    if (x > 0) {
        seq_res = heavy_sqrt_work(x, iters);
    } else {
        seq_res = heavy_log_work(x, iters);
    }
    double t_seq = omp_get_wtime() - t0;

    // Speculative run: spawn both tasks and wait; select correct one
    double start = omp_get_wtime();
    double res_sqrt = 0.0, res_log = 0.0;
    double t_sqrt_start, t_sqrt_end, t_log_start, t_log_end;

    #pragma omp parallel
    {
        #pragma omp single
        {
            #pragma omp task shared(res_sqrt, t_sqrt_start, t_sqrt_end)
            {
                t_sqrt_start = omp_get_wtime();
                res_sqrt = heavy_sqrt_work(x, iters);
                t_sqrt_end = omp_get_wtime();
            }
            #pragma omp task shared(res_log, t_log_start, t_log_end)
            {
                t_log_start = omp_get_wtime();
                res_log = heavy_log_work(x, iters);
                t_log_end = omp_get_wtime();
            }
            #pragma omp taskwait
        }
    }
    double t_spec_total = omp_get_wtime() - start;

    // decide which result to keep
    double final_res;
    int chosen; // 0 => sqrt, 1 => log
    if (x > 0) { final_res = res_sqrt; chosen = 0; }
    else { final_res = res_log; chosen = 1; }

    // Compute wasted computation:
    double time_sqrt = t_sqrt_end - t_sqrt_start;
    double time_log  = t_log_end  - t_log_start;
    double wasted_time = (chosen == 0) ? time_log : time_sqrt;
    double total_task_time = time_sqrt + time_log;
    double wasted_percent = (total_task_time > 0.0) ? (wasted_time / total_task_time) * 100.0 : 0.0;

    printf("Input x = %g, threads = %d, iters = %lld\n", x, num_threads, iters);
    printf("Sequential time = %.6f s\n", t_seq);
    printf("Speculative total wall time = %.6f s\n", t_spec_total);
    printf("Task times: sqrt = %.6f s, log = %.6f s\n", time_sqrt, time_log);
    printf("Chosen branch = %s\n", (chosen==0) ? "sqrt" : "log");
    printf("Wasted computation = %.2f%% of total speculative task time\n", wasted_percent);
    printf("Speedup over sequential (seq/spec_total) = %.3f\n", t_seq / t_spec_total);

    return 0;
}
