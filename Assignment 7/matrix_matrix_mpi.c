#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

#define MASTER 0

// Function to print a matrix in a readable format
void print_matrix(const char *name, double *mat, int M, int N) {
    printf("--- %s (%d x %d) ---\n", name, M, N);
    for (int i = 0; i < M; i++) {
        printf("[");
        for (int j = 0; j < N; j++) {
            printf("%5.1f", mat[i * N + j]);
        }
        printf("]\n");
    }
}

// Function to initialize small matrices with simple, sequential values
void initialize_simple_matrices(double *A, double *B, int M, int K, int N) {
    // Set A[i][k] = i + 1
    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            A[i * K + k] = (double)(i + 1);
        }
    }
    // Set B[k][j] = j + 1
    for (int k = 0; k < K; k++) {
        for (int j = 0; j < N; j++) {
            B[k * N + j] = (double)(j + 1);
        }
    }
}

// Sequential calculation of a single element for verification
double check_element(double *A, double *B, int i, int j, int K, int N) {
    double sum = 0.0;
    for (int k = 0; k < K; k++) {
        sum += A[i * K + k] * B[k * N + j];
    }
    return sum;
}

int main(int argc, char** argv) {
    // Problem size: 4x4 matrices
    int M = 4; // Rows in A and C
    int K = 4; // Columns in A and Rows in B
    int N = 4; // Columns in B and C

    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (M % size != 0) {
        if (rank == MASTER) {
            fprintf(stderr, "Error: M (%d) must be divisible by the number of processes (%d). Please use -np 2 or -np 4.\n", M, size);
        }
        MPI_Finalize();
        return 1;
    }

    int local_rows = M / size;
    int local_A_size = local_rows * K;
    int local_C_size = local_rows * N;

    // Arrays declaration
    double *A = NULL, *B = NULL, *C = NULL;

    // Allocate local buffers on ALL processes. Use calloc to guarantee zero initialization.
    double *A_local = (double*)calloc(local_A_size, sizeof(double));
    double *B_local = (double*)calloc(K * N, sizeof(double)); // Holds the full matrix B
    double *C_local = (double*)calloc(local_C_size, sizeof(double));

    if (!A_local || !B_local || !C_local) {
        fprintf(stderr, "Error: Memory allocation failed on rank %d.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (rank == MASTER) {
        // Master allocates and initializes full matrices A, B, and C
        A = (double*)calloc(M * K, sizeof(double));
        B = (double*)calloc(K * N, sizeof(double));
        C = (double*)calloc(M * N, sizeof(double)); // Use calloc for C

        if (!A || !B || !C) {
            fprintf(stderr, "Error: Master memory allocation failed.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        initialize_simple_matrices(A, B, M, K, N);

        printf("Matrix-Matrix Multiplication (MPI)\n");
        printf("Size: (%d x %d) * (%d x %d) with %d processes\n", M, K, K, N, size);

        print_matrix("Input Matrix A", A, M, K);
        print_matrix("Input Matrix B", B, K, N);

        // Copy B into B_local before broadcast
        memcpy(B_local, B, K * N * sizeof(double));
    }


    // Distribute A rows using MPI_Scatter 
    MPI_Scatter(A, local_A_size, MPI_DOUBLE,
                A_local, local_A_size, MPI_DOUBLE,
                MASTER, MPI_COMM_WORLD);

    // Broadcast the entire matrix B to all processes
    MPI_Bcast(B_local, K * N, MPI_DOUBLE, MASTER, MPI_COMM_WORLD);

    double start_time = MPI_Wtime();
    // Compute local portion of C
    for (int i = 0; i < local_rows; i++) {
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < K; k++) {
                C_local[i * N + j] += A_local[i * K + k] * B_local[k * N + j];
            }
        }
    }
    double end_time = MPI_Wtime();


    // Gather C blocks back into C on the master
    MPI_Gather(C_local, local_C_size, MPI_DOUBLE,
               C, local_C_size, MPI_DOUBLE,
               MASTER, MPI_COMM_WORLD);

    // --- Performance Analysis and Display (Master) ---
    if (rank == MASTER) {
        print_matrix("Result Matrix C (A x B)", C, M, N);

        // Final Verification Check
        double expected_c00 = check_element(A, B, 0, 0, K, N);
        double expected_c33 = check_element(A, B, 3, 3, K, N);

        printf("\n--- Verification ---\n");
        printf("C[0,0] (Parallel) = %.1f | C[0,0] (Sequential Check) = %.1f\n", C[0], expected_c00);
        printf("C[3,3] (Parallel) = %.1f | C[3,3] (Sequential Check) = %.1f\n", C[M*N - 1], expected_c33);

        printf("\n--- Performance ---\n");
        printf("M-M Multiplication completed in %.6f seconds with %d processes.\n",
               end_time - start_time, size);

        free(A);
        free(B);
        free(C);
    }

    // Free memory on all processes
    free(A_local);
    free(B_local);
    free(C_local);

    MPI_Finalize();
    return 0;
}
