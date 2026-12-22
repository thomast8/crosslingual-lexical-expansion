#!/usr/bin/env python3

import argparse

import h5py


def check_word_in_group(hdf5_file, group_path, word):
    with h5py.File(hdf5_file, "r") as f:
        obj = f.get(group_path)
        if not obj:
            print(f"Group or dataset '{group_path}' not found in the file.")
            return False

        if isinstance(obj, h5py.Dataset):
            return check_word_in_dataset(obj, group_path, word)
        elif isinstance(obj, h5py.Group):
            return check_word_in_group_obj(obj, group_path, word)
        else:
            print(f"Unsupported HDF5 object type for '{group_path}'.")
            return False


def check_word_in_dataset(dataset, group_path, word):
    # Check attributes
    if check_attributes(dataset.attrs, word, f"dataset '{group_path}'"):
        return True

    # Check data
    data = dataset[...]
    if isinstance(data, (str, bytes)):
        if word in str(data):
            print(f"Word '{word}' found in dataset '{group_path}' with value: {data}")
            return True
    elif hasattr(data, "__iter__"):
        if any(word in str(item) for item in data):
            print(f"Word '{word}' found in dataset '{group_path}'.")
            return True

    print(f"Word '{word}' not found in dataset '{group_path}'.")
    return False


def check_word_in_group_obj(group, group_path, word):
    # Check group keys
    if check_group_keys(group.keys(), word, group_path):
        return True

    # Check group attributes
    if check_attributes(group.attrs, word, f"group '{group_path}'"):
        return True

    # Check datasets within the group
    for key, dataset in group.items():
        if isinstance(dataset, h5py.Dataset):
            if check_word_in_dataset(dataset, key, word):
                return True

    print(f"Word '{word}' not found in group '{group_path}'.")
    return False


def check_attributes(attrs, word, context):
    for attr_key, attr_value in attrs.items():
        if word in str(attr_value) or word in attr_key:
            print(f"Word '{word}' found in attribute: '{attr_key}' -> " f"{attr_value} in {context}")
            return True
    return False


def check_group_keys(keys, word, group_path):
    for key in keys:
        if word in key:
            print(f"Word '{word}' found in dataset/group name: '{key}' " f"in group '{group_path}'")
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description="Search for a word in a specific group or dataset of an HDF5 file.")
    parser.add_argument("hdf5_file", help="Path to the HDF5 file")
    parser.add_argument("group_path", help="Path to the group or dataset inside the HDF5 file")
    parser.add_argument("word", help="The word to search for")

    args = parser.parse_args()

    check_word_in_group(args.hdf5_file, args.group_path, args.word)


if __name__ == "__main__":
    main()
