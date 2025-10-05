#include <mpi.h>
#include <stdio.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int send_data = rank * 10; // Each process sends a unique value
    int recv_data;

    // Determine left and right neighbors
    int right_neighbor = (rank + 1) % size;
    int left_neighbor = (rank - 1 + size) % size;

    if (rank % 2 == 0) { // Even ranks
        MPI_Send(&send_data, 1, MPI_INT, right_neighbor, 0, MPI_COMM_WORLD);
        MPI_Recv(&recv_data, 1, MPI_INT, left_neighbor, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    } else { // Odd ranks
        MPI_Recv(&recv_data, 1, MPI_INT, left_neighbor, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Send(&send_data, 1, MPI_INT, right_neighbor, 0, MPI_COMM_WORLD);
    }

    printf("Process %d sent %d to process %d and received %d from process %d.\n",
           rank, send_data, right_neighbor, recv_data, left_neighbor);

    MPI_Finalize();
    return 0;
}