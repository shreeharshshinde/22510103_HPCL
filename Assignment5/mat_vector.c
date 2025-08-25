#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

int main() {
    int N = 30000;
    double *A = (double*)malloc(N * N * sizeof(double));
    double *x = (double*)malloc(N * sizeof(double));
    double *y = (double*)malloc(N * sizeof(double));

    for (int i = 0; i < N; i++) {
        x[i] = 1.0;
        for (int j = 0; j < N; j++)
            A[i * N + j] = 1.0;
    }
    double start = omp_get_wtime();
    for (int i = 0; i < N; i++) {
        y[i] = 0.0;
        for (int j = 0; j < N; j++)
            y[i] += A[i * N + j] * x[j];
    }
    double end = omp_get_wtime();
    printf("Matrix of size N: %d\n",N);
    printf("Sequential time: %f\n", end - start);
    start = omp_get_wtime();
    int i,j;
    #pragma omp parallel for shared(A, x, y, N) private(i, j)
    for (i = 0; i < N; i++) {
        y[i] = 0.0;
        for (j = 0; j < N; j++)
            y[i] += A[i * N + j] * x[j];
    }
    end = omp_get_wtime();
    printf("Parallel time: %f\n", end - start);
    free(A); free(x); free(y);
    return 0;
}