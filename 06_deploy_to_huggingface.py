# 06_deploy_to_huggingface.py

from huggingface_hub import HfApi, create_repo, upload_folder
import os

def main():
    """
    Main function to programmatically create a Hugging Face Space and
    upload all necessary files for the Streamlit application.
    """
    print("--- Stage 6: Programmatic Deployment to Hugging Face Started ---")


    # --- Configuration ---
    hf_username = "Erneski" 
    repo_name = "extraalearn-lead-predictor"
    repo_id = f"{hf_username}/{repo_name}"

    # Local folder containing all files to upload
    local_deployment_folder = "deployment"

    # Files that must be present in the deployment folder
    required_files = {
        "app": os.path.join(local_deployment_folder, "app.py"),
        "requirements": os.path.join(local_deployment_folder, "requirements.txt"),
        "model": os.path.join(local_deployment_folder, "extraa_learn_extensive_random_model.joblib")
    }

    print(f"\n[INFO] Preparing to deploy to Hugging Face Space: {repo_id}")

    # --- Create the Repository (Space) ---
    print(f"\n[INFO] Creating repository '{repo_id}' on Hugging Face...")
    try:
        create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="docker",
            exist_ok=True # Do not fail if the repo already exists
        )
        print("[SUCCESS] Repository created or already exists.")
    except Exception as e:
        print(f"[ERROR] Failed to create repository. Reason: {e}")
        return

    # --- Upload Files ---
    print(f"\n[INFO] Uploading files from '{local_deployment_folder}' to the Space...")
    try:
        # The upload_folder function uploads the contents of a folder to a repo
        upload_folder(
            folder_path=local_deployment_folder,
            repo_id=repo_id,
            repo_type="space"
        )
        print("[SUCCESS] All files uploaded successfully.")
    except Exception as e:
        print(f"[ERROR] Failed to upload files. Reason: {e}")
        return

    space_url = f"https://huggingface.co/spaces/{repo_id}"
    print("\n--- Deployment process initiated! ---")
    print(f"Your app is being built. Check the status and access it here:")
    print(f"URL: {space_url}")

if __name__ == "__main__":
    main()
    print("Script ready.")
