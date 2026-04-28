import os
import re
import glob
import ebooklib
from bs4 import BeautifulSoup
from ebooklib import epub


def extract_epub_text(epub_path):
    """读取 epub 文件并提取纯文本内容"""
    try:
        book = epub.read_epub(epub_path)
    except Exception as e:
        print(f"  读取失败: {e}")
        return ""

    texts = []
    for item in book.get_items():
        if item.get_type() == ebooklib.ITEM_DOCUMENT:
            soup = BeautifulSoup(item.get_body_content(), "html.parser")
            for tag in soup(["script", "style"]):
                tag.decompose()
            text = soup.get_text(separator="\n")
            text = re.sub(r"\n\s*\n", "\n", text.strip())
            if text:
                texts.append(text)

    return "\n\n".join(texts)


def main():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    epub_files = glob.glob(os.path.join(project_dir, "*.epub"))

    if not epub_files:
        print("未找到 .epub 文件")
        return

    print(f"发现 {len(epub_files)} 个 epub 文件")

    for epub_path in epub_files:
        base_name = os.path.splitext(os.path.basename(epub_path))[0]
        txt_path = os.path.join(project_dir, "数据", f"{base_name}.txt")

        if os.path.exists(txt_path):
            print(f"跳过（已存在）: {base_name}")
            continue

        print(f"正在处理: {base_name}")
        text = extract_epub_text(epub_path)

        if not text:
            print(f"  提取内容为空，跳过")
            continue

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(text)

        char_count = len(text.replace("\n", ""))
        print(f"  已保存（{char_count} 字）")


if __name__ == "__main__":
    main()
