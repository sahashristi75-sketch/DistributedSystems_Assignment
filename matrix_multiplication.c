#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char *argv[])
{
    int rank, size;
    int n = 0, m = 0, r = 0;
    int valid = 1;

    int *A = NULL, *B = NULL, *C = NULL;
    int *local_A, *local_C;
    int *sendcounts, *displs;

    // 1. Initialize MPI
    MPI_Init(&argc, &argv);

    // 2. Find process ID and total number of processes
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // 3. Root process takes input
    if (rank == 0)
    {
        printf("Enter dimensions n, m and r: ");
        fflush(stdout);

        if (scanf("%d %d %d", &n, &m, &r) != 3 ||
            n <= 0 || m <= 0 || r <= 0)
        {
            valid = 0;
        }

        if (valid)
        {
            A = malloc((size_t)n * m * sizeof(int));
            B = malloc((size_t)m * r * sizeof(int));
            C = malloc((size_t)n * r * sizeof(int));

            if (A == NULL || B == NULL || C == NULL)
                valid = 0;
        }

        if (valid)
        {
            printf("Enter elements of Matrix A (%d x %d):\n", n, m);

            for (int i = 0; i < n * m; i++)
            {
                if (scanf("%d", &A[i]) != 1)
                    valid = 0;
            }

            printf("Enter elements of Matrix B (%d x %d):\n", m, r);

            for (int i = 0; i < m * r; i++)
            {
                if (scanf("%d", &B[i]) != 1)
                    valid = 0;
            }
        }
    }

    // 4. Inform all processes if input is valid
    MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (!valid)
    {
        if (rank == 0)
            printf("Invalid input or memory allocation failed.\n");

        MPI_Finalize();
        return 1;
    }

    // 5. Broadcast matrix dimensions
    int dimensions[3];

    if (rank == 0)
    {
        dimensions[0] = n;
        dimensions[1] = m;
        dimensions[2] = r;
    }

    MPI_Bcast(dimensions, 3, MPI_INT, 0, MPI_COMM_WORLD);

    n = dimensions[0];
    m = dimensions[1];
    r = dimensions[2];

    // 6. Allocate matrix B in other processes
    if (rank != 0)
    {
        B = malloc((size_t)m * r * sizeof(int));

        if (B == NULL)
            MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // 7. Calculate rows assigned to each process
    sendcounts = malloc(size * sizeof(int));
    displs = malloc(size * sizeof(int));

    if (sendcounts == NULL || displs == NULL)
        MPI_Abort(MPI_COMM_WORLD, 1);

    int base = n / size;
    int remainder = n % size;
    int offset = 0;

    for (int i = 0; i < size; i++)
    {
        int rows = base + (i < remainder ? 1 : 0);

        sendcounts[i] = rows * m;
        displs[i] = offset;

        offset += sendcounts[i];
    }

    int local_rows = base + (rank < remainder ? 1 : 0);

    local_A = malloc((size_t)(local_rows > 0 ? local_rows : 1)
                     * m * sizeof(int));

    local_C = malloc((size_t)(local_rows > 0 ? local_rows : 1)
                     * r * sizeof(int));

    if (local_A == NULL || local_C == NULL)
        MPI_Abort(MPI_COMM_WORLD, 1);

    // 8. Distribute rows of matrix A
    MPI_Scatterv(
        A, sendcounts, displs, MPI_INT,
        local_A, local_rows * m, MPI_INT,
        0, MPI_COMM_WORLD
    );

    // 9. Share complete matrix B with all processes
    MPI_Bcast(B, m * r, MPI_INT, 0, MPI_COMM_WORLD);

    // 10. Perform local matrix multiplication
    for (int i = 0; i < local_rows; i++)
    {
        for (int j = 0; j < r; j++)
        {
            local_C[i * r + j] = 0;

            for (int k = 0; k < m; k++)
            {
                local_C[i * r + j] +=
                    local_A[i * m + k] * B[k * r + j];
            }
        }
    }

    // 11. Prepare counts for collecting result matrix C
    for (int i = 0; i < size; i++)
        sendcounts[i] = (sendcounts[i] / m) * r;

    offset = 0;

    for (int i = 0; i < size; i++)
    {
        displs[i] = offset;
        offset += sendcounts[i];
    }

    // 12. Collect partial results
    MPI_Gatherv(
        local_C, local_rows * r, MPI_INT,
        C, sendcounts, displs, MPI_INT,
        0, MPI_COMM_WORLD
    );

    // 13. Display final matrix
    if (rank == 0)
    {
        printf("\nResultant Matrix C (%d x %d):\n", n, r);

        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < r; j++)
                printf("%d\t", C[i * r + j]);

            printf("\n");
        }
    }

    // 14. Free allocated memory
    free(local_A);
    free(local_C);
    free(sendcounts);
    free(displs);
    free(B);

    if (rank == 0)
    {
        free(A);
        free(C);
    }

    // 15. End MPI
    MPI_Finalize();

    return 0;
}
