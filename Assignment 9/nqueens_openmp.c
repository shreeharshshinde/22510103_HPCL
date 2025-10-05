// nqueens_openmp.c
// Compile: gcc -O3 -fopenmp nqueens_openmp.c -o nqueens_openmp
// Usage: ./nqueens_openmp N num_threads  (e.g., ./nqueens_openmp 14 4)

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

static long long solutions = 0;

// Helper: check if placing queen at col is safe w.r.t. positions[0..row-1]
int safe(int *positions, int row, int col) {
    for (int r = 0; r < row; ++r) {
        int c = positions[r];
        if (c == col) return 0;
        if (abs(c - col) == abs(r - row)) return 0;
    }
    return 1;
}

// Classic backtracking from given row
void backtrack(int N, int *positions, int row, long long *local_count) {
    if (row == N) {
        (*local_count)++;
        return;
    }
    for (int col = 0; col < N; ++col) {
        if (safe(positions, row, col)) {
            positions[row] = col;
            backtrack(N, positions, row + 1, local_count);
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        printf("Usage: %s N num_threads\n", argv[0]);
        return 1;
    }
    int N = atoi(argv[1]);
    int num_threads = atoi(argv[2]);
    omp_set_num_threads(num_threads);

    // Sequential run (single thread) for baseline
    double t0 = omp_get_wtime();
    long long seq_count = 0;
    {
        int *positions = (int*)malloc(sizeof(int) * N);
        // sequential: loop first-row placements in single thread
        for (int c = 0; c < N; ++c) {
            positions[0] = c;
            long long local = 0;
            backtrack(N, positions, 1, &local);
            seq_count += local;
        }
        free(positions);
    }
    double t_seq = omp_get_wtime() - t0;

    // Parallel run: spawn tasks for each first-row placement
    double tp0 = omp_get_wtime();
    solutions = 0;
    #pragma omp parallel
    {
        #pragma omp single
        {
            for (int c = 0; c < N; ++c) {
                #pragma omp task firstprivate(c) shared(solutions)
                {
                    int *positions = (int*)malloc(sizeof(int) * N);
                    positions[0] = c;
                    long long local = 0;
                    backtrack(N, positions, 1, &local);
                    free(positions);
                    #pragma omp atomic
                    solutions += local;
                } // task
            } // for
            // wait for tasks
            #pragma omp taskwait
        } // single
    } // parallel
    double t_par = omp_get_wtime() - tp0;

    printf("N = %d, threads = %d\n", N, num_threads);
    printf("Sequential solutions = %lld, time = %.6f s\n", seq_count, t_seq);
    printf("Parallel   solutions = %lld, time = %.6f s\n", solutions, t_par);
    double speedup = t_seq / t_par;
    double efficiency = speedup / num_threads;
    printf("Speedup = %.3f, Efficiency = %.3f\n", speedup, efficiency);

    return 0;
}
