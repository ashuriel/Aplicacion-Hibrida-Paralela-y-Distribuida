#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <omp.h>

#define N 400

int main(int argc, char* argv[]) {
    int rank, size;
    int i, j, k;
    double start, end;

    int* A = NULL;
    int* B = NULL;
    int* C = NULL;

    int rows_per_process;
    int* local_A;
    int* local_C;

    MPI_Init(&argc, &argv);

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    rows_per_process = N / size;

    B = (int*)malloc(N * N * sizeof(int));
    local_A = (int*)malloc(rows_per_process * N * sizeof(int));
    local_C = (int*)malloc(rows_per_process * N * sizeof(int));

    if (rank == 0) {
        A = (int*)malloc(N * N * sizeof(int));
        C = (int*)malloc(N * N * sizeof(int));

        for (i = 0; i < N; i++) {
            for (j = 0; j < N; j++) {
                A[i * N + j] = 1;
                B[i * N + j] = 1;
                C[i * N + j] = 0;
            }
        }
    }

    MPI_Bcast(B, N * N, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Scatter(
        A,
        rows_per_process * N,
        MPI_INT,
        local_A,
        rows_per_process * N,
        MPI_INT,
        0,
        MPI_COMM_WORLD
    );

    start = MPI_Wtime();

#pragma omp parallel for private(i, j, k)
    for (i = 0; i < rows_per_process; i++) {
        for (j = 0; j < N; j++) {
            local_C[i * N + j] = 0;
            for (k = 0; k < N; k++) {
                local_C[i * N + j] += local_A[i * N + k] * B[k * N + j];
            }
        }
    }

    MPI_Gather(
        local_C,
        rows_per_process * N,
        MPI_INT,
        C,
        rows_per_process * N,
        MPI_INT,
        0,
        MPI_COMM_WORLD
    );

    end = MPI_Wtime();

    if (rank == 0) {
        printf("Multiplicacion completada correctamente.\n");
        printf("Tamano de matriz: %d x %d\n", N, N);
        printf("Procesos MPI utilizados: %d\n", size);
        printf("Hilos OpenMP por proceso: %d\n", omp_get_max_threads());
        printf("Tiempo total de ejecucion: %f segundos\n", end - start);
        printf("Valor de prueba C[0][0]: %d\n", C[0]);
    }

    free(B);
    free(local_A);
    free(local_C);

    if (rank == 0) {
        free(A);
        free(C);
    }

    MPI_Finalize();

    return 0;
}