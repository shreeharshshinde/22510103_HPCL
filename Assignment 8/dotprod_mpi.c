#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define MASTER 0

int main(int argc, char** argv) {
    int N = 1000000;  // vector size

    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    double *A = NULL, *B = NULL;
    double *local_A = NULL, *local_B = NULL;

    int local_size = N / size;

    if (rank == MASTER) {
        A = (double*)malloc(N * sizeof(double));
        B = (double*)malloc(N * sizeof(double));
        for (int i = 0; i < N; i++) {
            A[i] = 1.0;   // simple init
            B[i] = 2.0;
        }
    }

    local_A = (double*)malloc(local_size * sizeof(double));
    local_B = (double*)malloc(local_size * sizeof(double));

    MPI_Scatter(A, local_size, MPI_DOUBLE, local_A, local_size, MPI_DOUBLE, MASTER, MPI_COMM_WORLD);
    MPI_Scatter(B, local_size, MPI_DOUBLE, local_B, local_size, MPI_DOUBLE, MASTER, MPI_COMM_WORLD);

    double local_sum = 0.0;
    double start_time = MPI_Wtime();
    for (int i = 0; i < local_size; i++) {
        local_sum += local_A[i] * local_B[i];
    }
    double end_time = MPI_Wtime();

    double global_sum = 0.0;
    MPI_Reduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MASTER, MPI_COMM_WORLD);

    if (rank == MASTER) {
        printf("Dot Product = %.1f\n", global_sum);
        printf("Completed in %.6f seconds with %d processes.\n", end_time - start_time, size);
    }

    free(local_A); free(local_B);
    if (rank == MASTER) { free(A); free(B); }

    MPI_Finalize();
    return 0;
}
