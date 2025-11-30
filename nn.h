#pragma once
#include <cuda_runtime.h>
#include <iostream>
#include <cmath>

struct Layer {
    int in_size;
    int out_size;
    float *weights;   // out_size x in_size
    float *biases;    // out_size
};

// Inicializa pesos e biases aleatoriamente
void initLayer(Layer &layer) {
    for(int i = 0; i < layer.out_size * layer.in_size; i++)
        layer.weights[i] = ((float)rand()/RAND_MAX - 0.5f);
    for(int i = 0; i < layer.out_size; i++)
        layer.biases[i] = 0.0f;
}

// Função de ativação ReLU
__device__ float relu(float x) { return fmaxf(0.0f, x); }
__device__ float relu_deriv(float x) { return x > 0.0f ? 1.0f : 0.0f; }
