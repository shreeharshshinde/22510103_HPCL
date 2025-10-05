#include <mpi.h>
#include <stdio.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    // We need at least 2 processes for this deadlock example
    if (world_size < 2) {
        if (world_rank == 0) {
            fprintf(stderr, "This program requires at least 2 processes to deadlock.\n");
        }
        MPI_Finalize();
        return 1;
    }

    int number = 0;

    // Process 0's logic
    if (world_rank == 0) {
        int partner_rank = 1;
        printf("Process 0: Sending number %d to process %d...\n", number, partner_rank);
        
        // This is a blocking send. It might wait for P1 to call MPI_Recv.
        MPI_Send(&number, 1, MPI_INT, partner_rank, 0, MPI_COMM_WORLD);

        // THIS LINE IS NEVER REACHED. P1 is stuck on its own Send call.
        printf("Process 0: Receiving from process %d...\n", partner_rank);
        MPI_Recv(&number, 1, MPI_INT, partner_rank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    } 
    // Process 1's logic
    else if (world_rank == 1) {
        int partner_rank = 0;
        printf("Process 1: Sending number %d to process %d...\n", number, partner_rank);

        // This is also a blocking send. It might wait for P0 to call MPI_Recv.
        MPI_Send(&number, 1, MPI_INT, partner_rank, 0, MPI_COMM_WORLD);

        // THIS LINE IS NEVER REACHED. P0 is stuck on its own Send call.
        printf("Process 1: Receiving from process %d...\n", partner_rank);
        MPI_Recv(&number, 1, MPI_INT, partner_rank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    MPI_Finalize();
    return 0;
}