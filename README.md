#Mini Projeto de Aprendizado CUDA + C++

Este projeto é um mini laboratório para estudar redes neurais básicas usando C++ e CUDA, entendendo como a CPU e a GPU interagem, como funcionam os ponteiros, a memória unificada (cudaMallocManaged) e kernels simples.

O objetivo é entender o que acontece por baixo do PyTorch, com forward pass, ativação ReLU e manipulação de memória GPU.

## Pré-requisitos

- CUDA Toolkit instalado no seu sistema

   -  No Linux: sudo apt install nvidia-cuda-toolkit ou baixe do site da NVIDIA

- C++ Compiler compatível com CUDA (g++ ou clang++)

- NVIDIA GPU (ou suporte a CUDA)

## Como compilar e rodar

1. Compile o código com nvcc:

```nvcc main.cu -o main```


2. Execute o programa:

```./main```


O programa vai calcular um forward pass simples de uma rede neural linear com ReLU e imprimir os resultados na tela.

##  Estrutura do projeto

- main.cu → Código principal com kernel forward e manipulação de memória unificada

- particles.csv (opcional) → Pode ser usado para salvar saídas e visualizar em Python

- viewPhysch.py (opcional) → Visualização 3D das saídas geradas

## Conceitos abordados

- Ponteiros em C++ (float *ptr)

- Memória unificada com cudaMallocManaged

- Kernels CUDA (forward<<<blocks, threads>>>)

- Forward pass simples de rede neural

- unção de ativação ReLU

- Sincronização CPU↔GPU com cudaDeviceSynchronize()

## Próximos passos de aprendizado

- Adicionar mais neurônios / camadas (MLP)

- Implementar outras funções de ativação (GELU, Sigmoid)

- Criar kernels de softmax e layer normalization

- Multiplicações de matrizes grandes usando cublasSgemm para simular camadas de Transformers

