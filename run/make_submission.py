import argparse
import subprocess
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Create a submission zip file.")
    parser.add_argument(
        "--output_filepath",
        type=Path,
        required=True,
        help="Path to save the output zip file."
    )
    parser.add_argument(
        "--ckpt_filepath",
        type=Path,
        required=True,
        help="Path to the model checkpoint file to include in the zip."
    )
    args = parser.parse_args()
    return args


def create_git_archive(repo_path, output_file, ref='HEAD', format='zip', prefix=''):
    """
    Creates a git archive of a specified reference in a Git repository.

    Args:
        repo_path (str): The path to the Git repository.
        output_file (str): The path and filename for the output archive.
        ref (str): The Git reference (branch, tag, commit hash) to archive. Defaults to 'HEAD'.
        format (str): The archive format (e.g., 'zip', 'tar', 'tar.gz'). Defaults to 'zip'.
        prefix (str): A directory prefix to add to each file in the archive. Defaults to ''.
    """
    command = [
        'git',
        'archive',
        f'--format={format}',
        f'--output={output_file}',
    ]
    if prefix:
        command.append(f'--prefix={prefix}/')
    command.append(ref)

    try:
        result = subprocess.run(
            command,
            cwd=repo_path,  # Execute the command in the repository's directory
            check=True,      # Raise an exception for non-zero exit codes
            capture_output=True, # Capture stdout and stderr
            text=True        # Decode output as text
        )
        print(f"Archive created successfully at: {output_file}")
        if result.stdout:
            print("STDOUT:", result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
    except subprocess.CalledProcessError as e:
        print(f"Error creating archive: {e}")
        print("STDOUT:", e.stdout)
        print("STDERR:", e.stderr)
    except FileNotFoundError:
        print("Error: 'git' command not found. Please ensure Git is installed and in your PATH.")


def main(args):
    # Pack current code files into .zip 
    # with git archive from the current dir
    create_git_archive(
        repo_path='.',
        output_file=args.output_filepath,
        ref='HEAD',
        format='zip',
        prefix='code'
    )

    # TODO: extract only state_dict and params from the checkpoint
    # Use zip command to add the ckpt file to the existing zip archive
    subprocess.run(
        ['zip', '-j', args.output_filepath, args.ckpt_filepath],
        check=True
    )
    
    # Rename the checkpoint file inside the zip to 'ckpt.pth'
    # with printf "@ old_name.txt\n@=new_name.txt\n" | zipnote -w archive.zip
    subprocess.run(
        ['printf', f"@ {args.ckpt_filepath.name}\n@=ckpt.pth\n", '|', 'zipnote', '-w', args.output_filepath],
        check=True
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)
