import pyabf
import pandas as pd
import numpy as np
import os
import traceback


def abf_to_csv(input_path, output_path=None, recursive=False):
    """
    Convert ABF files to CSV format, supporting both single file and batch processing.

    Automatically determines processing mode based on input and output paths:
    - If input is a single .abf file and output is a file path: single file conversion
    - If input is a folder and output is a folder path: batch conversion

    Parameters:
        input_path: Path to input ABF file or folder containing ABF files
        output_path: Optional output path (file or folder)
        recursive: Whether to recursively process subfolders when input is a folder

    Returns:
        Tuple of (success_count, failure_count)
    """

    # Helper function to process a single file
    def process_single_file(abf_file_path, output_csv_path=None):
        try:
            # Verify input file existence
            if not os.path.exists(abf_file_path):
                print(f"Error: File does not exist - {abf_file_path}")
                return None

            # Load ABF file
            abf = pyabf.ABF(abf_file_path)
            print(f"Successfully loaded ABF file: {os.path.basename(abf_file_path)}")
            print(f"Version: {abf.abfVersion}, Channels: {abf.channelCount}, Sampling rate: {abf.dataRate} Hz")
            print(f"Total data points: {abf.dataPointCount}")

            # Determine output path with validation
            if output_csv_path is None:
                # Use default path if not specified
                file_dir = os.path.dirname(abf_file_path)
                file_name = os.path.splitext(os.path.basename(abf_file_path))[0]
                output_csv_path = os.path.join(file_dir, f"{file_name}.csv")
                print(f"Will output to default path: {output_csv_path}")
            else:
                # Validate provided output path is not a directory
                if os.path.isdir(output_csv_path):
                    print(f"Output path is a directory, auto-correcting...")
                    # Create filename based on input and use provided directory
                    file_name = os.path.splitext(os.path.basename(abf_file_path))[0]
                    output_csv_path = os.path.join(output_csv_path, f"{file_name}.csv")
                    print(f"Corrected output path: {output_csv_path}")

            # Create output directory if it doesn't exist
            output_dir = os.path.dirname(output_csv_path)
            if not os.path.exists(output_dir):
                os.makedirs(output_dir, exist_ok=True)
                print(f"Created output directory: {output_dir}")

            # Calculate time axis
            sampling_rate = abf.dataRate  # Sampling rate (Hz)
            sampling_interval = 1.0 / sampling_rate  # Sampling interval (seconds)
            total_points = abf.dataPointCount  # Total number of data points
            time = np.linspace(0, (total_points - 1) * sampling_interval, total_points)
            print(f"Generated time axis: {len(time)} points, from {time[0]:.6f}s to {time[-1]:.6f}s")

            # Prepare data dictionary
            data = {"Time (s)": time}

            # Process each channel
            for channel in range(abf.channelCount):
                print(f"Processing channel {channel + 1}/{abf.channelCount}")

                # Get channel data
                channel_data = abf.data[channel]
                print(f"Channel {channel + 1} data length: {len(channel_data)}")

                # Ensure data length matches time axis
                if len(channel_data) != len(time):
                    print(f"Warning: Channel {channel + 1} data length mismatch, truncating/padding")
                    if len(channel_data) > len(time):
                        channel_data = channel_data[:len(time)]
                    else:
                        channel_data = np.pad(channel_data, (0, len(time) - len(channel_data)),
                                              mode='constant', constant_values=np.nan)

                # Get channel name and unit
                channel_name = f"Channel {channel + 1}"
                channel_unit = ""

                # Try to get channel name (compatible with different pyabf versions)
                if hasattr(abf, 'channelNames') and channel < len(abf.channelNames):
                    channel_name = abf.channelNames[channel]
                elif hasattr(abf, 'channelList') and channel < len(abf.channelList):
                    channel_name = abf.channelList[channel]

                # Try to get unit
                if hasattr(abf, 'adcUnits') and channel < len(abf.adcUnits):
                    channel_unit = abf.adcUnits[channel]

                column_name = f"{channel_name} ({channel_unit})" if channel_unit else channel_name
                data[column_name] = channel_data

            # Create DataFrame and save
            df = pd.DataFrame(data)
            df.to_csv(output_csv_path, index=False)
            print(f"Successfully saved CSV file: {output_csv_path}")

            return output_csv_path

        except Exception as e:
            print(f"\nConversion failed: {str(e)}")
            print("Error details:")
            traceback.print_exc()
            return None

    # Main logic to determine processing mode
    success = 0
    failed = 0

    # Check if input path exists
    if not os.path.exists(input_path):
        print(f"Error: Input path does not exist - {input_path}")
        return (success, failed)

    # Determine if input is a file or directory
    if os.path.isfile(input_path):
        # Single file processing
        # Check if it's an ABF file
        if not input_path.lower().endswith('.abf'):
            print(f"Error: Input file is not an ABF file - {input_path}")
            return (success, failed)

        print(f"Processing single file: {input_path}")
        result = process_single_file(input_path, output_path)
        if result:
            success = 1
        else:
            failed = 1

    elif os.path.isdir(input_path):
        # Batch processing
        print(f"Processing directory: {input_path} (recursive={recursive})")

        # Validate output directory if provided
        output_dir = output_path
        if output_dir is not None:
            if os.path.isfile(output_dir):
                print(f"Warning: Output path is a file, using its directory instead")
                output_dir = os.path.dirname(output_dir)
            os.makedirs(output_dir, exist_ok=True)
            print(f"All outputs will be saved to: {output_dir}")

        # Collect all ABF files
        abf_files = []
        if recursive:
            for root, _, files in os.walk(input_path):
                for file in files:
                    if file.lower().endswith('.abf'):
                        abf_files.append(os.path.join(root, file))
        else:
            for file in os.listdir(input_path):
                file_path = os.path.join(input_path, file)
                if os.path.isfile(file_path) and file.lower().endswith('.abf'):
                    abf_files.append(file_path)

        total = len(abf_files)
        print(f"Found {total} ABF files, starting batch conversion...")

        for i, abf_file in enumerate(abf_files, 1):
            print(f"\nProcessing file {i}/{total}: {abf_file}")

            # Determine output path for this file
            if output_dir:
                file_name = os.path.splitext(os.path.basename(abf_file))[0]
                output_csv_path = os.path.join(output_dir, f"{file_name}.csv")
            else:
                output_csv_path = None  # Use default path

            result = process_single_file(abf_file, output_csv_path)
            if result:
                success += 1
            else:
                failed += 1

        print(f"\nBatch processing completed: Total {total} files, {success} succeeded, {failed} failed")
    else:
        print(f"Error: Input path is neither a file nor a directory - {input_path}")

    return (success, failed)


# Example usage
if __name__ == "__main__":
    # Example 1: Convert single file
    # abf_to_csv("demo/8 uM GSH 700 mV 40 nm 1mM KCl_258s-318s.abf", "demo/demo.csv")

    # Example 2: Batch convert all files in folder to another folder
    abf_to_csv("data/merged_ABF", "data/merged_ABF", recursive=False)
