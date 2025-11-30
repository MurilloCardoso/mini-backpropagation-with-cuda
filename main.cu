#include "nn.h"
#include <cuda_runtime.h>
#include <iostream>

#define BLOCK_SIZE 256

// Forward pass (multiplicação de matriz simples + ReLU)
__global__ void forward(float *input, float *weights, float *biases, float *output, int in_size, int out_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < out_size) {
        float sum = biases[idx];
        for(int i = 0; i < in_size; i++)
            sum += weights[idx * in_size + i] * input[i];
        output[idx] = fmaxf(0.0f, sum);  // ReLU
    }
}

int main() {
    srand(time(0));

    // Criar uma camada simples: 1 entrada, 1 saída
    Layer layer;
    layer.in_size = 1;
    layer.out_size = 1;
    cudaMallocManaged(&layer.weights, layer.in_size * layer.out_size * sizeof(float));
    cudaMallocManaged(&layer.biases, layer.out_size * sizeof(float));
    initLayer(layer);

    float *d_input, *d_output;
    cudaMallocManaged(&d_input, sizeof(float));
    cudaMallocManaged(&d_output, sizeof(float));

    // Treinar para y = 2x + 1
    float x_train[4] = {0.0f, 1.0f, 2.0f, 3.0f};
    float y_train[4] = {1.0f, 3.0f, 5.0f, 7.0f};
    float lr = 0.01f;

    for(int epoch = 0; epoch < 1000; epoch++){
        float loss = 0.0f;
        for(int i = 0; i < 4; i++){
            d_input[0] = x_train[i];
            forward<<<1, BLOCK_SIZE>>>(d_input, layer.weights, layer.biases, d_output, layer.in_size, layer.out_size);
            cudaDeviceSynchronize();

            float error = d_output[0] - y_train[i];
            loss += error * error;

            // Backprop simples (gradiente da MSE + ReLU deriv)
            float grad = 2.0f * error * (d_output[0] > 0 ? 1.0f : 0.0f);
            layer.weights[0] -= lr * grad * x_train[i];
            layer.biases[0]  -= lr * grad;
        }
        if(epoch % 100 == 0)
            std::cout << "Epoch " << epoch << ", Loss = " << loss/4.0f << "\n";
    }

    std::cout << "Treinado: y = " << layer.weights[0] << "*x + " << layer.biases[0] << "\n";

    cudaFree(layer.weights);
    cudaFree(layer.biases);
    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}
