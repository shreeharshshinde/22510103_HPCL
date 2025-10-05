#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int N = 20; // Total number of elements in the array
    int* full_array = NULL;
    int final_sum = 0;

    // Root process (rank 0) creates and initializes the array
    if (rank == 0) {
        full_array = (int*)malloc(N * sizeof(int));
        printf("Original Array: ");
        for (int i = 0; i < N; i++) {
            full_array[i] = i + 1; // Array is 1, 2, 3, ..., N
            printf("%d ", full_array[i]);
        }
        printf("\n");
    }

    // Each process gets a chunk of the array
    int elements_per_proc = N / size;
    int* sub_array = (int*)malloc(elements_per_proc * sizeof(int));
    
    // Scatter the array from the root to all processes
    MPI_Scatter(full_array, elements_per_proc, MPI_INT, 
                sub_array, elements_per_proc, MPI_INT, 
                0, MPI_COMM_WORLD);

    // Each process computes the sum of its sub-array
    int local_sum = 0;
    for (int i = 0; i < elements_per_proc; i++) {
        local_sum += sub_array[i];
    }
    printf("Process %d calculated local sum: %d\n", rank, local_sum);

    // Reduce all local sums into the final sum on the root process
    MPI_Reduce(&local_sum, &final_sum, 1, MPI_INT, 
               MPI_SUM, 0, MPI_COMM_WORLD);

    // The root process prints the final result
    if (rank == 0) {
        printf("\nFinal sum of all elements is: %d\n", final_sum);
        // The correct sum for 1 to 20 is (20 * 21) / 2 = 210
        free(full_array);
    }
    free(sub_array);

    MPI_Finalize();
    return 0;
}