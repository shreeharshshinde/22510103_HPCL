#include<stdio.h>
#include<omp.h>
#include<stdlib.h>

int main()
{
	int N=2000;
	int i,j,k;
	int **A=(int **)malloc(N*sizeof(int *));
	int **B=(int **)malloc(N*sizeof(int *));
	int **C1=(int **)malloc(N*sizeof(int *));
	int **C2=(int **)malloc(N*sizeof(int *));

	for(i=0;i<N;i++) {
		A[i]=(int *)malloc(N*sizeof(int));
		B[i]=(int *)malloc(N*sizeof(int));
		C1[i]=(int *)calloc(N,sizeof(int));
		C2[i]=(int *)calloc(N,sizeof(int));
	}

	for(i=0;i<N;i++) {
		for(j=0;j<N;j++) {
		  A[i][j]=i+j;
		  B[i][j]=i-j;
		}
	}
	double start1=omp_get_wtime();
	for(i=0;i<N;i++) {
	  	for(j=0;j<N;j++) {
			for(k=0;k<N;k++){
				C1[i][j]+=A[i][k]+B[k][j];
			}
    	}
	}
	double end1=omp_get_wtime();
	double start2=omp_get_wtime();
	#pragma omp parallel for private(i,j,k) shared(A,B,C2,N)
	for(i=0;i<N;i++)
	{
	  	for(j=0;j<N;j++)
	  	{
	    	for(k=0;k<N;k++){
				C2[i][j]+=A[i][k]*B[k][j];
	    	}
	  	}
	}
	double end2=omp_get_wtime();

	printf("Matrix Multiplication (N=%d)\n",N);
	printf("Sequential time: %f seconds\n",end1-start1);
	printf("Parallel Time: %f seconds\n",end2-start2);

	for(i=0;i<N;i++) {
	  	free(A[i]);
	  	free(B[i]);
	  	free(C1[i]);
	 	free(C2[i]);
	}
	free(A);free(B);free(C1);free(C2);
	return 0;
}