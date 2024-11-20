import os
import sys
from utils import create_decoder_input_files
import configparser

if len(sys.argv) > 1:
    cur_datetime = str(sys.argv[1])
    config_base_folder = "runs"
else:
    cur_datetime = ""
    config_base_folder = "configs"
print(cur_datetime)

config = configparser.ConfigParser()
config.read(os.path.join(config_base_folder, cur_datetime, "config_create_input_files.ini"))

# Print the contents of the config file
for section in config.sections():
    print(f'[{section}]')
    for key, value in config.items(section):
        print(f'{key} = {value}')
    print()


file_names_and_paths = config["file_names_and_paths"]
mode = config.get("general", "mode")

if __name__ == '__main__':
    print("############################################")
    print("input train path is " + file_names_and_paths["train_path"])
    print("input val path is " + file_names_and_paths["val_path"])
    print("output folder is " + file_names_and_paths["output_folder"])
    print("############################################")

    create_decoder_input_files(
        data_folder=file_names_and_paths["ecg_folder"],
        output_folder=file_names_and_paths["output_folder"],
        label_type=config.get("file_creation_params", "label_type"),
        sampling_rate=config.getint("file_creation_params", "sampling_rate"),
        num_classes=config.getint("file_creation_params", "num_classes"),
        replace_abbr_text=config.getboolean("file_creation_params", "replace_abbr_text"),
        min_word_freq=config.getint("file_creation_params", "min_word_freq"),
        vocab_size=config.getint("file_creation_params", "vocab_size"),
        max_len=config.getint("file_creation_params", "max_len"),
        translate_comments = config.getboolean("file_creation_params", "translate_comments"),
        split_method = config.get("file_creation_params", "split_method")
        )
