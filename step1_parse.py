import time
from pathlib import Path
import pymupdf4llm

pdf_path = Path("test.pdf")
if not pdf_path.exists():
    print("没找到 test.pdf，请确认文件已放入 paper_agent 文件夹且命名正确。")
else:
    print("开始解析 test.pdf ...")
    start = time.time()
    md_text = pymupdf4llm.to_markdown(str(pdf_path))
    Path("parsed_paper.md").write_text(md_text, encoding="utf-8")
    print(f"解析完成！耗时 {time.time() - start:.2f} 秒，共提取 {len(md_text)} 个字符，已保存为 parsed_paper.md")
