
from pathlib import Path

from src.asset_generator import CloudflareImageClient


def main():

    client = CloudflareImageClient()

    output_path = Path(
        "outputs/cloudflare_test.png"
    )

    prompt = """
    Photorealistic full-body portrait of exactly one adult woman.

    She is wearing a simple white dress.
    She stands upright facing directly toward the camera.
    Her entire head and both feet are visible.
    Plain light gray studio background.
    No other people.
    """

    client.generate_image(
        prompt=prompt,
        output_path=output_path,
        width=512,
        height=768,
        reference_paths=[]
    )

    print("\n圖片測試成功！")
    print("圖片位置：", output_path)


if __name__ == "__main__":
    main()
