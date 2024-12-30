# ECG-Comment-Generation-Public

This repository contains the code used for the experiments described in our manuscript [Automated Medical Report Generation for ECG Data: Bridging Medical Text and Signal Processing with Deep Learning](https://arxiv.org/abs/2412.04067) on the PTB-XL dataset. If you use this code for your work, please cite the paper as 
```bibtex
@article{bleich2024automated,
  title={Automated Medical Report Generation for ECG Data: Bridging Medical Text and Signal Processing with Deep Learning},
  author={Bleich, Amnon and Linnemann, Antje and Diem, Bjoern H and Conrad, Tim OF},
  journal={arXiv preprint arXiv:2412.04067},
  year={2024}
}
```
This repository includes scripts for:
- **Preprocessing**:  
  Use `create_input_files.py` to preprocess the raw PTB-XL dataset and generate input files in the required format. These files are saved in `.h5py` format and will be used for training the models.

- **Training and Testing**:  
  Train encoder-decoder models using either:
  - `train_lstm_decoder.py`: For LSTM-based decoders.
  - `train_transformer_decoder.py`: For Transformer-based decoders.

  Both scripts generate training, validation, and test METEOR scores during the training process.

- **Inference**:  
  Use `caption.py` for generating captions from the ECG data using a trained model. This script also computes evaluation metrics (e.g., BLEU, METEOR scores) and visualizes attention weights for interpretability.

## Requirements

The required dependencies are listed in the `requirements.txt` file. To set up the environment, you can install all the necessary packages using the following command:  
```sh
pip install -r requirements.txt
```

### Key Dependencies:
- Python 3.x
- PyTorch
- Matplotlib
- Pandas
- NLTK
- scikit-image
- NumPy
- configparser
- h5py
- tqdm

Ensure you are using a PyTorch version compatible with your CUDA installation. For CUDA 12.1, you can use the following command:
```sh
pip install torch==2.2.1 torchvision==0.17.1 torchaudio==2.2.1 --index-url https://download.pytorch.org/whl/cu121
```
## Setup

1. **Clone the Repository**:
    ```sh
    git clone https://git.zib.de/ableich/caption_generator/
    cd caption_generator
    ```

2. **Install Required Packages**:

   - If using **Python > 3.10**:
     - Remove `EasyNMT` from the `requirements.txt` file.
     - Manually install `fasttext` from a wheel file before installing `EasyNMT`.  
       Install fasttext from the wheel file available at:  
       [https://pypi.org/project/fasttext-wheel/#files](https://pypi.org/project/fasttext-wheel/#files)  
       Then install EasyNMT with:  
       ```sh
       pip install EasyNMT --no-deps
       ```
     - Install the remaining dependencies:
       ```sh
       pip install -r requirements.txt
       ```

   - If using **Python 3.10** (or earlier versions, as applicable):
     - Install all dependencies directly:
       ```sh
       pip install -r requirements.txt
       ```

   - In a Python console (ensure the virtual environment is activated if needed):
     ```python
     >>> import nltk
     >>> nltk.download('punkt_tab')
     ```

4. **Prepare Configuration Files**:
    - Edit or verify the configuration files located in the `configs` folder to match your setup and requirements.
    - Key configuration files include:
        - `config_create_input_files.ini`: Used for preprocessing the raw PTB-XL dataset and generating `.h5py` input files.
        - `config_train_lstm_decoder.ini`: Specifies training parameters for the LSTM-based decoder.
        - `config_train_transformer_decoder.ini`: Specifies training parameters for the Transformer-based decoder.
        - `config_caption.ini`: Contains settings for inference and visualization.

5. **Run Scripts**:
    - Execute the workflow using the following steps:
        1. **Preprocessing**:
           Generate the input files required for training by running:
           ```sh
           python create_input_files.py
           ```
        2. **Training**:
           Train a model using one of the training scripts:
           - For the LSTM-based decoder:
             ```sh
             python train_lstm_decoder.py
             ```
           - For the Transformer-based decoder:
             ```sh
             python train_transformer_decoder.py
             ```
        3. **Inference and Visualization**:
           Use the trained model for generating captions and creating visualizations:
           ```sh
           python caption.py
           ```

Refer to the documentation and configuration files for detailed setup and execution instructions.