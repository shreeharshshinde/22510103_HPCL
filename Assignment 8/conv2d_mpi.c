#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define MASTER 0

// Initialize image with simple values
void init_image(double *img, int M, int N) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++)
            img[i*N + j] = (double)(i + j);
}

// Initialize kernel (e.g., simple blur kernel)
void init_kernel(double *kernel, int K) {
    for (int i = 0; i < K*K; i++)
        kernel[i] = 1.0; // all ones for simplicity
}

// Perform convolution for local rows
void convolve(double *input, double *kernel, double *output,
              int M, int N, int K, int start_row, int end_row) {
    int pad = K / 2;
    for (int i = start_row; i < end_row; i++) {
        for (int j = 0; j < N; j++) {
            double sum = 0.0;
            for (int ki = -pad; ki <= pad; ki++) {
                for (int kj = -pad; kj <= pad; kj++) {
                    int ii = i + ki;
                    int jj = j + kj;
                    if (ii >= 0 && ii < M && jj >= 0 && jj < N) {
                        sum += input[ii*N + jj] * kernel[(ki+pad)*K + (kj+pad)];
                    }
                }
            }
            output[i*N + j] = sum;
        }
    }
}

int main(int argc, char** argv) {
    int M = 8, N = 8;   // image size
    int K = 3;          // kernel size (3x3)

    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    double *image = NULL, *kernel = NULL, *output = NULL;
    image = (double*)malloc(M*N*sizeof(double));
    kernel = (double*)malloc(K*K*sizeof(double));
    output = (double*)calloc(M*N, sizeof(double));

    if (rank == MASTER) {
        init_image(image, M, N);
        init_kernel(kernel, K);
    }

    // Broadcast image and kernel to all processes
    MPI_Bcast(image, M*N, MPI_DOUBLE, MASTER, MPI_COMM_WORLD);
    MPI_Bcast(kernel, K*K, MPI_DOUBLE, MASTER, MPI_COMM_WORLD);

    int rows_per_proc = M / size;
    int start_row = rank * rows_per_proc;
    int end_row = (rank == size - 1) ? M : start_row + rows_per_proc;

    double start_time = MPI_Wtime();
    convolve(image, kernel, output, M, N, K, start_row, end_row);
    double end_time = MPI_Wtime();

    // Gather results
    MPI_Reduce(rank == MASTER ? MPI_IN_PLACE : output, output, M*N, MPI_DOUBLE, MPI_SUM, MASTER, MPI_COMM_WORLD);

    if (rank == MASTER) {
        printf("2D Convolution completed in %.6f seconds with %d processes.\n",
               end_time - start_time, size);
        printf("--- Sample output matrix ---\n");
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                printf("%6.1f", output[i*N + j]);
            }
            printf("\n");
        }
    }

    free(image); free(kernel); free(output);
    MPI_Finalize();
    return 0;
}
