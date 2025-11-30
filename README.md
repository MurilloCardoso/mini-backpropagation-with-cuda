
### Ainda é só o forward pass

Depois vou adicionar os cálculos do gradiente da função de perda: backpropagation do ReLU, gradiente dos pesos e, por fim, atualização dos pesos para o aprendizado.

# Mini projeto: Aprendizado com CUDA + C++

Este projeto é um mini laboratório para estudar redes neurais básicas usando C++ e CUDA. O objetivo é entender a interação CPU↔GPU, ponteiros, memória unificada (cudaMallocManaged) e kernels simples.

Aqui buscamos entender o que acontece por baixo do PyTorch, com um forward pass, ativação ReLU e manipulação de memória na GPU.

## Pré-requisitos

- CUDA Toolkit instalado
    - No Linux: sudo apt install nvidia-cuda-toolkit ou baixe do site da NVIDIA
- Compilador C++ compatível com CUDA (g++ ou clang++)
- GPU NVIDIA com suporte a CUDA

## Como compilar e rodar

1. Compile o código com nvcc:

```bash
nvcc main.cu -o main
```

2. Execute o programa:

```bash
./main
```

O programa calcula um forward pass simples de uma rede neural linear com ReLU e imprime os resultados.

## Estrutura do projeto

- main.cu — código principal com kernel de forward e uso de memória unificada  
- particles.csv (opcional) — pode ser usado para salvar saídas e visualizar em Python  
- viewPhysch.py (opcional) — visualização 3D das saídas geradas

## Conceitos abordados

- Ponteiros em C++ (float *ptr)  
- Memória unificada com cudaMallocManaged  
- Kernels CUDA (forward<<<blocks, threads>>>)  
- Forward pass simples de rede neural  
- Função de ativação ReLU  
- Sincronização CPU↔GPU com cudaDeviceSynchronize()

## Próximos passos

- Adicionar mais neurônios / camadas (MLP)  
- Implementar outras funções de ativação (GELU, Sigmoid)  
- Criar kernels de softmax e layer normalization  
- Usar cublasSgemm para multiplicações de matrizes grandes e simular camadas de Transformers

