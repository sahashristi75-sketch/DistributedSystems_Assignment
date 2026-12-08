# Distributed Matrix Multiplication Using MPI in C

## Objective
To implement distributed matrix multiplication using MPI in C and understand parallel processing and communication between multiple processes.

## Description
This project performs matrix multiplication using the Message Passing Interface (MPI).

The program accepts two matrices of user-defined dimensions:
- Matrix A: n x m
- Matrix B: m x r
- Result Matrix C: n x r

The rows of Matrix A are distributed among multiple MPI processes. Each process calculates its assigned portion of the result, and the root process collects the partial results.


## Technologies Used
- C Programming Language
- MPI (Message Passing Interface)
- Open MPI
- GCC Compiler
- Ubuntu Linux

## Compilation
```bash
mpicc matrix_multiplication.c -o matrix
```

## Execution
```bash
mpirun -np 4 ./matrix
```

