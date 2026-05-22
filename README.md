# Classificação de Dígitos Manuscritos com CNN no MNIST

![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![Dataset](https://img.shields.io/badge/Dataset-MNIST-blue)
![Model](https://img.shields.io/badge/Model-CNN-green)

Este projeto apresenta um pipeline de **Machine Learning supervisionado** para classificação de dígitos manuscritos utilizando o dataset **MNIST** e uma **Rede Neural Convolucional**, CNN.

O objetivo é demonstrar, de forma prática e organizada, as principais etapas de um projeto de visão computacional: carregamento dos dados, análise exploratória, pré-processamento, construção da arquitetura, treinamento, avaliação, análise de erros, inferência em imagens externas e salvamento do modelo treinado.

---

## Visão geral

O MNIST é um dos datasets mais tradicionais para estudo de visão computacional e classificação de imagens. Ele contém imagens em escala de cinza de dígitos manuscritos, de `0` a `9`, com dimensão de **28 x 28 pixels**.

Neste projeto, uma CNN é treinada para identificar automaticamente qual dígito está presente em cada imagem.

O fluxo desenvolvido no notebook contempla:

1. carregamento do dataset MNIST;
2. análise exploratória das imagens e distribuição das classes;
3. normalização dos pixels;
4. adequação do formato das imagens para entrada em uma CNN;
5. construção e compilação do modelo;
6. treinamento com validação;
7. uso de callbacks para controle do treinamento;
8. avaliação no conjunto de teste;
9. geração de matriz de confusão e relatório de classificação;
10. análise de predições incorretas;
11. inferência em amostras individuais;
12. teste com imagem externa;
13. salvamento e carregamento do modelo treinado.

---

## Dataset

O dataset MNIST é composto por:

- **60.000 imagens de treino**;
- **10.000 imagens de teste**;
- imagens em escala de cinza;
- resolução de **28 x 28 pixels**;
- 10 classes, representando os dígitos de `0` a `9`.

As imagens são originalmente representadas por valores inteiros entre `0` e `255`. Durante o pré-processamento, esses valores são normalizados para a escala entre `0` e `1`, facilitando o treinamento da rede neural.

---

## Tecnologias utilizadas

O projeto foi desenvolvido em Python, utilizando as seguintes bibliotecas:

- **TensorFlow/Keras**: construção, treinamento e persistência da rede neural;
- **NumPy**: manipulação de arrays e operações numéricas;
- **Pandas**: organização de métricas e tabelas;
- **Matplotlib**: visualização de imagens, gráficos e resultados;
- **Scikit-learn**: métricas de avaliação, matriz de confusão e relatório de classificação;
- **Pillow**: leitura e pré-processamento de imagens externas;
- **Jupyter Notebook**: desenvolvimento, documentação e execução do experimento.

---

## Arquitetura do modelo

A arquitetura utilizada é uma Rede Neural Convolucional simples e eficiente para classificação de imagens pequenas.

```text
Entrada: imagem 28 x 28 x 1
↓
Conv2D: 32 filtros, kernel 3 x 3, ativação ReLU
↓
MaxPooling2D: pool 2 x 2
↓
Conv2D: 64 filtros, kernel 3 x 3, ativação ReLU
↓
MaxPooling2D: pool 2 x 2
↓
Flatten
↓
Dense: 128 neurônios, ativação ReLU
↓
Dropout: 0.30
↓
Dense: 10 neurônios, ativação Softmax
```

A saída do modelo possui 10 neurônios, um para cada classe possível. A função `softmax` retorna uma distribuição de probabilidades, permitindo identificar qual dígito o modelo considera mais provável.

---

## Estratégia de treinamento

O treinamento utiliza:

- otimizador **Adam**;
- função de perda **Sparse Categorical Crossentropy**;
- métrica principal **Accuracy**;
- validação interna com `validation_split`;
- `EarlyStopping` para interromper o treinamento quando a perda de validação deixa de melhorar;
- `ModelCheckpoint` para salvar automaticamente a melhor versão do modelo.

Essa abordagem reduz o risco de overfitting e preserva o melhor modelo obtido durante o treinamento.

---

## Avaliação do modelo

A avaliação é realizada no conjunto de teste, composto por imagens que não foram utilizadas durante o treinamento.

As principais análises realizadas são:

- cálculo da perda e acurácia no conjunto de teste;
- matriz de confusão;
- relatório de classificação por classe;
- inspeção visual de exemplos classificados incorretamente;
- comparação entre classe real, classe predita e confiança do modelo.

---

## Como executar o projeto

### 1. Clone o repositório

```bash
git clone https://github.com/JoaoReiiis/MNIST.git
cd MNIST
```

### 2. Crie e ative um ambiente virtual

Com `venv`:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Instale as dependências

```bash
pip install tensorflow scikit-learn matplotlib pandas numpy pillow ipywidgets notebook
```

Em seguida, execute as células em ordem.

---

## Teste com imagem externa

O notebook também permite testar imagens externas contendo dígitos manuscritos.

Para utilizar essa funcionalidade:

1. crie uma pasta chamada `image`;
2. adicione uma imagem contendo apenas um dígito;
3. utilize formatos como `.png`, `.jpg`, `.jpeg`, `.bmp` ou `.webp`;
4. execute a seção de inferência com imagem externa no notebook.

Exemplo:

```text
image/4.png
```

A imagem externa é pré-processada para se aproximar do formato do MNIST:

- conversão para escala de cinza;
- redimensionamento para 28 x 28 pixels;
- normalização dos pixels;
- ajuste de contraste quando necessário;
- adequação do formato para entrada no modelo.

Para melhores resultados, use uma imagem com fundo simples, bom contraste e dígito centralizado.

---

## Salvamento e carregamento do modelo

Durante o treinamento, a melhor versão do modelo é salva automaticamente na pasta `models/`.

Exemplo de carregamento posterior:

```python
from tensorflow import keras

modelo = keras.models.load_model("models/melhor_modelo_mnist.keras")
```

Isso permite reutilizar o modelo treinado sem a necessidade de executar novamente todo o processo de treinamento.

---

## Autor

Desenvolvido por **João Reis**.
