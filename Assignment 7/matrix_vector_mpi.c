#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define MASTER 0

// Function to print a vector (used for x and y)
void print_vector(const char *name, double *vec, int size) {
    printf("%s = [", name);
    for (int i = 0; i < size; i++) {
        printf("%.1f", vec[i]);
        if (i < size - 1) {
            printf(", ");
        }
    }
    printf("]\n");
}

// Function to initialize small matrices/vectors with simple, sequential values
void initialize_simple_data(double *A, double *x, int M, int N) {
    // A: Set A[i][j] = i + 1
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            A[i * N + j] = (double)(i + 1); 
        }
    }
    // x: Set x[j] = 1.0 (for easy verification: y[i] = M * 1.0)
    for (int j = 0; j < N; j++) {
        x[j] = 1.0; 
    }
}

// Function to perform the local computation (A_local * x)
void local_multiply(double *A_local, double *x, double *y_local, int local_rows, int N) {
    for (int i = 0; i < local_rows; i++) {
        y_local[i] = 0.0;
        for (int j = 0; j < N; j++) {
            y_local[i] += A_local[i * N + j] * x[j];
        }
    }
}


int main(int argc, char** argv) {
    // SIMPLIFIED PROBLEM SIZE: 8 rows, 4 columns.
    // Recommended run: mpirun -np 4 ./mv_simple
    int M = 8; // Total rows in A
    int N = 4; // Total columns in A (and size of x)

    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (M % size != 0) {
        if (rank == MASTER) {
            fprintf(stderr, "Error: M (%d) must be divisible by the number of processes (%d). Please run with -np 2, 4, or 8.\n", M, size);
        }
        MPI_Finalize();
        return 1;
    }
    
    int local_rows = M / size;
    
    // Arrays declaration
    double *A = NULL, *x = NULL, *y = NULL;
    double *A_local = (double*)malloc(local_rows * N * sizeof(double));
    double *y_local = (double*)malloc(local_rows * sizeof(double));

    // Allocate x on all processes
    x = (double*)malloc(N * sizeof(double));

    if (rank == MASTER) {
        A = (double*)malloc(M * N * sizeof(double));
        y = (double*)malloc(M * sizeof(double));
        initialize_simple_data(A, x, M, N);
        
        printf("Matrix-Vector Multiplication (MPI)\n");
        printf("Size: (%d x %d) * (%d x 1) with %d processes\n", M, N, N, size);
        
        // Print the input vector x
        print_vector("Input Vector x", x, N);
        printf("\n");
    }

    // --- Communication 1: Distribute A rows and Broadcast x ---

    // Distribute rows of A using MPI_Scatter
    MPI_Scatter(A, local_rows * N, MPI_DOUBLE, 
                A_local, local_rows * N, MPI_DOUBLE, 
                MASTER, MPI_COMM_WORLD);

    // Broadcast vector x to all processes
    MPI_Bcast(x, N, MPI_DOUBLE, MASTER, MPI_COMM_WORLD);

    // --- Computation ---
    double start_time = MPI_Wtime();
    local_multiply(A_local, x, y_local, local_rows, N);
    double end_time = MPI_Wtime();

    // --- Communication 2: Gather y results ---

    // Gather results from y_local back into y on the master
    MPI_Gather(y_local, local_rows, MPI_DOUBLE, 
               y, local_rows, MPI_DOUBLE, 
               MASTER, MPI_COMM_WORLD);

    // --- Performance Analysis and Display ---
    if (rank == MASTER) {
        printf("--- Result Vector y (M x 1) ---\n");
        print_vector("Result Vector y", y, M);
        
        printf("\n--- Performance ---\n");
        printf("M-V Multiplication completed in %.6f seconds with %d processes.\n", 
               end_time - start_time, size);
        
        free(A);
        free(y);
    }
    
    // Free memory on all processes
    free(A_local);
    free(x);
    free(y_local);

    MPI_Finalize();
    return 0;
}