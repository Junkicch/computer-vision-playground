# 👁️ Vision Lab: Projetos de Visão Computacional

Este repositório contém uma coleção de ferramentas e notebooks para processamento de imagem e visão computacional em tempo real, utilizando tecnologias modernas como **MediaPipe**, **PyTorch**, **CLIPSeg** e **Gemini Vision**.

O projeto foi projetado para ser **universal**, funcionando perfeitamente tanto em **Windows** quanto em **Linux (WSL)**.

## 🚀 Funcionalidades Principais

### 1. Reconhecimento de Gestos (`webcam_gestures.ipynb`)
Reconhece gestos de mão em tempo real via webcam com alta precisão.
- **Gestos Suportados:** 👍 (Polegar para cima), 👎 (Polegar para baixo), ✌️ (Vitória), 👌 (OK), 👊 (Punho fechado), ✋ (Palma aberta), ☝️ (Apontando), 🤘 (Sinal de Rock).
- **Destaque:** Implementação robusta que não depende de utilitários legados do MediaPipe, garantindo compatibilidade total.

### 2. Detecção de Objetos e Mãos (`webcam_mediapipe.ipynb`)
- Detecta e rastreia as mãos (pontos de articulação).
- Identifica mais de 80 categorias de objetos do cotidiano (pessoas, cadeiras, notebooks, etc.) em tempo real.

### 3. Classificação de Imagens com Deep Learning
- **LeNet-5 (`lenet5_pytorch.ipynb`):** Implementação clássica da arquitetura LeNet-5 usando PyTorch para classificar dígitos manuscritos (MNIST).
- **MobileNet (`mobilenet_timm.ipynb`):** Uso de modelos pré-treinados de última geração via biblioteca `timm`.

### 4. Segmentação e Detecção Avançada
- **CLIPSeg (`clipseg_segmentation.ipynb`):** Segmentação de imagens baseada em texto.
- **YOLOS (`yolos_detection.ipynb`):** Detecção de objetos utilizando Transformers (Vision Transformers).
- **Gemini Vision (`gemini_vision.ipynb`):** Integração com a API do Google Gemini para análise semântica de imagens.

---

## 🛠️ Requisitos e Instalação

### 1. Clonar o repositório
```bash
git clone <url-do-repositorio>
cd vc
```

### 2. Criar ambiente virtual (Recomendado)
**No Windows (PowerShell):**
```powershell
python -m venv vc
.\vc\Scripts\activate
```

**No Linux/WSL:**
```bash
python3 -m venv vc
source vc/bin/activate
```

### 3. Instalar dependências
```bash
pip install opencv-python mediapipe torch torchvision timm jupyter matplotlib
```

---

## 💻 Como Executar

1. Inicie o Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
2. Abra o arquivo desejado (ex: `webcam_gestures.ipynb`).
3. Execute todas as células (`Cell` -> `Run All`).

---

## 📝 Notas de Versão (Compatibilidade)

- **MediaPipe:** Os scripts de webcam foram atualizados para a nova API de `Tasks`, eliminando erros de `AttributeError: module 'mediapipe' has no attribute 'solutions'`.
- **Câmera:** Ao rodar no Windows via PowerShell, certifique-se de que nenhum outro aplicativo (Zoom, Teams, etc.) esteja utilizando a webcam.
- **Modelos:** O download dos modelos `.task` (Hand Landmarker, Gesture Recognizer) é feito automaticamente na primeira execução.

---
Desenvolvido para exploração e aprendizado em IA e Visão Computacional. 🤖
