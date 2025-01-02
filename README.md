# ECG-Comment-Generation-Public

This repository contains the code used for the experiments described in our manuscript [Automated Medical Report Generation for ECG Data: Bridging Medical Text and Signal Processing with Deep Learning](https://arxiv.org/abs/2412.04067) on the [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) dataset. If you use this code for your work, please cite the paper as 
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

## Dataset Acknowledgment

This repository utilizes the **PTB-XL** dataset for experiments. When using this resource, please cite the following:

1. Wagner, P., Strodthoff, N., Bousseljot, R., Samek, W., & Schaeffter, T. (2022). PTB-XL, a large publicly available electrocardiography dataset (version 1.0.3). PhysioNet. https://doi.org/10.13026/kfzx-aw45

2. Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F.I., Samek, W., Schaeffter, T. (2020). PTB-XL: A Large Publicly Available ECG Dataset. Scientific Data. https://doi.org/10.1038/s41597-020-0495-6

Additionally, please include the standard citation for PhysioNet:

Goldberger, A., Amaral, L., Glass, L., Hausdorff, J., Ivanov, P. C., Mark, R., ... & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. Circulation [Online]. 101 (23), pp. e215–e220.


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

Ensure you are using a PyTorch version compatible with your CUDA installation. For CUDA 12.1, you can use the following 

## Setup

1. **Clone the Repository**:
    ```sh
    git clone https://git.zib.de/ableich/ecg-comment-generation-public.git
    cd ecg-comment-generation-public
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

   - After installation of all required packages (including NLTK), in a Python console (ensure the virtual environment is activated if needed):
     ```python
     >>> import nltk
     >>> nltk.download('punkt_tab')
     ```

3. **Configure CUDA Compatibility**:
   For CUDA compatibility, ensure you install the PyTorch version that matches your CUDA version. For example, for CUDA 12.4:
   ```sh
   pip install torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 --index-url https://download.pytorch.org/whl/cu124
   ```

### Functions

- **Preprocessing**:  
  Use `create_input_files.py` to preprocess the PTB-XL dataset. This script converts the raw dataset into `.h5py` files, which serve as input for training the models.

- **Training**:  
  - `train_lstm_decoder.py`: Trains the model using an LSTM-based decoder, generating metrics such as METEOR during training and validation.
  - `train_transformer_decoder.py`: Trains the model using a Transformer-based decoder, producing similar metrics and saving model checkpoints.

- **Inference**:  
  Use `caption.py` to generate captions for ECG data with a trained model. This script also computes evaluation metrics (e.g., BLEU and METEOR scores) and generates attention weight visualizations.

---

### Outputs

1. **Training**:
   - Model checkpoints for both LSTM and Transformer decoders.
   - Training, validation, and test METEOR scores.

2. **Inference**:
   - Generated captions for ECG data.
   - Visualizations of attention weights.
   - BLEU and METEOR scores for evaluating caption quality.

## Usage
1. **Prepare Configuration Files**:
    - Edit or verify the configuration files located in the `configs` folder to match your setup and requirements.
    - Key configuration files include:
        - `config_create_input_files.ini`: Used for preprocessing the raw PTB-XL dataset and generating `.h5py` input files.
        - `config_train_lstm_decoder.ini`: Specifies training parameters for the LSTM-based decoder.
        - `config_train_transformer_decoder.ini`: Specifies training parameters for the Transformer-based decoder.
        - `config_caption.ini`: Contains settings for inference and visualization.

2. **Run Scripts**:
    - Execute the workflow using the following steps:
        1. **Preprocessing**:
           Generate the input files required for training by running:
           ```sh
           python create_input_files.py
           ```
        2. **Training**:
           Update the dataset_folder in the respective config file to the output folder of the file creation from the previous step. Then train a model using one of the training scripts:
           - For the LSTM-based decoder:
             ```sh
             python train_lstm_decoder.py
             ```
           - For the Transformer-based decoder:
             ```sh
             python train_transformer_decoder.py
             ```
        3. **Inference and Visualization**:
           Use the trained model (by specifying its path in the config file) for generating captions and creating visualizations:
           ```sh
           python caption.py
           ```
        
        Refer to the documentation and configuration files for detailed setup and execution instructions.






