#include <stdio.h>

int main(int argc, char *argv[]) {
    
    printf("Number of arguments: %d\n", argc);
    printf("-------------------------\n");

    // Loop through the argv array and print each argument
    // We start the loop at 0 to see the program name as well.
    for (int i = 0; i < argc; i++) {
        printf("argv[%d]: %s\n", i, argv[i]);
    }

    return 0; // Indicates successful execution
}