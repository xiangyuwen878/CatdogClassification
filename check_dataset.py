import os
import re
import hashlib
import time

# 合法图片后缀
VALID_IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png'}

# 标准命名规则（兼容 cat、dog 和自定义 other 三种前缀）
VALID_NAME_PATTERN = re.compile(r'^(cat|dog|other)\.\d+\.(jpg|jpeg|png)$', re.IGNORECASE)


def calculate_file_md5(file_path):
    """计算文件的 MD5 值，采用分块读取方式避免内存占用过高"""
    hash_md5 = hashlib.md5()
    try:
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b''):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    except Exception:
        return None


def scan_directory(data_root, dir_name, md5_storage):
    """扫描指定数据集目录（如 training_set）下的所有子文件夹"""
    target_path = os.path.join(data_root, dir_name)
    if not os.path.exists(target_path):
        print(f"[警告] 路径不存在: {target_path}")
        return 0

    print(f"\n正在验证: {dir_name}")
    print("-" * 50)

    total_files = 0
    valid_naming = 0
    invalid_naming = 0
    invalid_samples = []

    # 动态获取所有一级子文件夹
    subfolders = [
        f for f in os.listdir(target_path)
        if os.path.isdir(os.path.join(target_path, f))
    ]

    for folder in subfolders:
        folder_path = os.path.join(target_path, folder)
        file_list = os.listdir(folder_path)

        folder_total = 0
        folder_valid = 0
        folder_invalid = 0
        folder_samples = []

        for file_name in file_list:
            file_path = os.path.join(folder_path, file_name)
            if not os.path.isfile(file_path):
                continue

            _, ext = os.path.splitext(file_name)
            ext = ext.lower()

            # 过滤非图片文件
            if ext not in VALID_IMG_EXTENSIONS:
                continue

            folder_total += 1

            # 记录图片的 MD5，用于后续去重检查
            md5_val = calculate_file_md5(file_path)
            if md5_val:
                if md5_val not in md5_storage:
                    md5_storage[md5_val] = []
                md5_storage[md5_val].append(file_path)

            # 校验文件命名合规性
            if VALID_NAME_PATTERN.match(file_name):
                folder_valid += 1
            else:
                folder_invalid += 1
                if len(folder_samples) < 5:
                    folder_samples.append(file_name)

        # 输出当前文件夹统计结果
        print(f"  {folder}:")
        print(f"    总数: {folder_total}")
        print(f"    合规命名: {folder_valid}")

        if folder_invalid > 0:
            print(f"    不合规命名: {folder_invalid}")
            print(f"    示例: {folder_samples}")
        else:
            print(f"    不合规命名: 0")

        total_files += folder_total
        valid_naming += folder_valid
        invalid_naming += folder_invalid

    print("-" * 50)
    print(f"结果汇总 ({dir_name}): 共 {total_files} 张图片")
    print(f"  合规: {valid_naming}, 不合规: {invalid_naming}")

    return total_files


def check_duplicates(md5_storage):
    """检查并打印重复文件信息"""
    duplicates = {
        k: v for k, v in md5_storage.items() if len(v) > 1
    }

    if not duplicates:
        print("\n未发现重复图片。")
        return

    print("\n发现重复图片 (MD5 校验一致):")
    print("-" * 50)

    group_count = 0
    for md5, paths in duplicates.items():
        group_count += 1
        if group_count > 5:
            print(f"... 剩余 {len(duplicates) - 5} 组重复未显示 ...")
            break

        print(f"重复组 {group_count}:")
        for path in paths[:3]:
            print(f"  - {path}")
        if len(paths) > 3:
            print(f"  ... 另有 {len(paths) - 3} 张重复图片")


if __name__ == "__main__":
    start_time = time.time()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_root = os.path.join(base_dir, "data")

    md5_map = {}

    print("=== 开始校验数据集结构 ===")
    train_count = scan_directory(data_root, "training_set", md5_map)
    test_count = scan_directory(data_root, "test_set", md5_map)

    print("\n" + "=" * 50)
    print("数据集校验完成。")
    print(f"总图片数量: {train_count + test_count}")
    print("=" * 50)

    check_duplicates(md5_map)

    elapsed = time.time() - start_time
    print(f"\n耗时: {elapsed:.2f} 秒")