#include <mpi.h>
#include <stdio.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int world_size, world_rank;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    printf("Communicator: MPI_COMM_WORLD, Group Size: %d, My Rank: %d\n", world_size, world_rank);

    MPI_Finalize();
    return 0;
}