#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

int main() {
    int N = 1000;
    int scalar = 5;
    int i, j;
    int **A = (int **)malloc(N * sizeof(int *));
    int **C1 = (int **)malloc(N * sizeof(int *));
    int **C2 = (int **)malloc(N * sizeof(int *)); 
    
    for (i = 0; i < N; i++) {
        A[i] = (int *)malloc(N * sizeof(int));
        C1[i] = (int *)malloc(N * sizeof(int));
        C2[i] = (int *)malloc(N * sizeof(int));
    }

    for(i = 0; i < N; i++) {
        for(j = 0; j < N; j++) {
            A[i][j] = i + j;
        }
    }

    double start_seq = omp_get_wtime();
    for(i = 0; i < N; i++) {
        for(j = 0; j < N; j++) {
            C1[i][j] = scalar * A[i][j];
        }
    }
    double end_seq = omp_get_wtime();
    double start_par = omp_get_wtime();
    #pragma omp parallel for private(i,j) shared(A,C2,scalar,N)
    for(i = 0; i < N; i++) {
        for(j = 0; j < N; j++) {
            C2[i][j] = scalar * A[i][j];
        }
    }
    double end_par = omp_get_wtime();
    printf("Matrix-Scalar Multiplication (N=%d)\n", N);
    printf("Sequential Time: %f seconds\n", end_seq - start_seq);
    printf("Parallel Time:   %f seconds\n", end_par - start_par);
    for (i = 0; i < N; i++) {
        free(A[i]);
        free(C1[i]);
        free(C2[i]);
    }
    free(A); free(C1); free(C2);
    return 0;
}
