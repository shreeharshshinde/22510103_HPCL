#include <stdio.h>
#include <omp.h>

int main() {
    int n, i;
    printf("Enter size of array: ");
    scanf("%d", &n);

    int arr[n], prefix[n], temp[n];
    printf("Enter %d elements:\n", n);
    for (i = 0; i < n; i++) {
        scanf("%d", &arr[i]);
        prefix[i] = arr[i];
    }

    printf("Input Array: ");
    for (i = 0; i < n; i++) {
        printf("%d ", arr[i]);
    }
    printf("\n");

    double start_serial, end_serial, start_parallel, end_parallel;

    start_serial = omp_get_wtime();
    int prefix_serial[n];
    prefix_serial[0] = arr[0];
    for (i = 1; i < n; i++) {
        prefix_serial[i] = prefix_serial[i - 1] + arr[i];
    }
    end_serial = omp_get_wtime();

    printf("Serial Prefix Sum: ");
    for (i = 0; i < n; i++) {
        printf("%d ", prefix_serial[i]);
    }
    printf("\n");

    start_parallel = omp_get_wtime();
    for (int step = 1; step < n; step *= 2) {
        #pragma omp parallel for
        for (i = 0; i < n; i++) {
            if (i >= step)
                temp[i] = prefix[i] + prefix[i - step];
            else
                temp[i] = prefix[i];
        }

        #pragma omp parallel for
        for (i = 0; i < n; i++) {
            prefix[i] = temp[i];
        }
    }
    end_parallel = omp_get_wtime();

    printf("Parallel Prefix Sum: ");
    for (i = 0; i < n; i++) {
        printf("%d ", prefix[i]);
    }
    printf("\n");

    printf("Time (Serial)   : %f seconds\n", end_serial - start_serial);
    printf("Time (Parallel) : %f seconds\n", end_parallel - start_parallel);

    return 0;
}
