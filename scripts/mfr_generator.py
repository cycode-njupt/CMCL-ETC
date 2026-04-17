
import os
import glob
import binascii
from PIL import Image
import scapy.all as scapy
from tqdm import tqdm
import numpy as np
import argparse
import random
import re


def makedir(path):
    """创建目录，支持多级目录创建"""
    try:
        os.makedirs(path, exist_ok=True)
    except Exception as E:
        print(f"创建目录失败 {path}: {E}")


def sanitize_filename(filename):
    """清理文件名中的非法字符，特别处理Windows下的长文件名"""
    # 替换所有Windows非法字符
    invalid_chars = ['<', '>', ':', '"', '/', '\\', '|', '?', '*']
    for char in invalid_chars:
        filename = filename.replace(char, '_')

    # 处理多个连续点号
    filename = re.sub(r'\.+', '.', filename)

    # 确保文件名长度不超过Windows限制（255字符）
    if len(filename) > 200:
        # 保留文件扩展名
        name, ext = os.path.splitext(filename)
        if len(ext) > 0:
            filename = name[:200 - len(ext)] + ext
        else:
            filename = filename[:200]

    return filename


def read_MFR_bytes(pcap_dir):
    try:
        packets = scapy.rdpcap(pcap_dir)
        data = []
        for packet in packets:
            try:
                if 'IP' in packet:
                    header = (binascii.hexlify(bytes(packet['IP']))).decode()
                    try:
                        if 'Raw' in packet:
                            payload = (binascii.hexlify(bytes(packet['Raw']))).decode()
                            header = header.replace(payload, '')
                        else:
                            payload = ''
                    except:
                        payload = ''

                    if len(header) > 160:
                        header = header[:160]
                    elif len(header) < 160:
                        header += '0' * (160 - len(header))
                    if len(payload) > 480:
                        payload = payload[:480]
                    elif len(payload) < 480:
                        payload += '0' * (480 - len(payload))
                    data.append((header, payload))
                    if len(data) >= 5:
                        break
            except Exception as e:
                continue

        if len(data) < 5:
            for i in range(5 - len(data)):
                data.append(('0' * 160, '0' * 480))

        final_data = ''
        for h, p in data:
            final_data += h
            final_data += p

        return final_data
    except Exception as e:
        print(f"读取pcap文件 {pcap_dir} 时出错: {e}")
        return None


def MFR_generator(flows_pcap_path, output_path, train_ratio=0.67):
    """
    将pcap流量数据转换为MFR图像格式，并划分为训练集和测试集
    """
    print(f"输入路径: {flows_pcap_path}")
    print(f"输出路径: {output_path}")

    # 检查输入目录是否存在
    if not os.path.exists(flows_pcap_path):
        print(f"错误: 输入目录 {flows_pcap_path} 不存在!")
        return

    # 获取所有pcap文件 - 使用Windows兼容的路径处理
    patterns = [
        os.path.join(flows_pcap_path, "*", "*", "*.pcap"),
        os.path.join(flows_pcap_path, "*", "*.pcap"),
        os.path.join(flows_pcap_path, "*.pcap")
    ]

    flows = []
    for pattern in patterns:
        found_files = glob.glob(pattern)
        print(f"搜索模式 '{pattern}' 找到 {len(found_files)} 个文件")
        flows.extend(found_files)

    flows = list(set(flows))  # 去重
    print(f"总共找到 {len(flows)} 个pcap文件")

    if len(flows) == 0:
        print("没有找到任何pcap文件，请检查路径和文件格式")
        return

    # 创建输出目录（确保使用正确的路径分隔符）
    makedir(output_path)
    makedir(os.path.join(output_path, "train"))
    makedir(os.path.join(output_path, "test"))

    # 获取所有类别（从文件路径中提取）
    classes = set()
    for flow in flows:
        # 使用os.path处理Windows路径
        flow_dir = os.path.dirname(flow)
        class_name = os.path.basename(flow_dir)
        if class_name and class_name != os.path.basename(flows_pcap_path):
            classes.add(class_name)

    # 如果没有找到类别，使用默认类别
    if not classes:
        classes = {"unknown"}

    print(f"找到 {len(classes)} 个类别: {list(classes)}")

    # 为每个类别创建目录（使用正确的路径分隔符）
    for class_name in classes:
        makedir(os.path.join(output_path, "train", class_name))
        makedir(os.path.join(output_path, "test", class_name))

    # 随机打乱文件顺序
    random.shuffle(flows)

    # 按比例划分训练集和测试集
    split_idx = int(len(flows) * train_ratio)
    train_flows = flows[:split_idx]
    test_flows = flows[split_idx:]

    print(f"训练集: {len(train_flows)} 个文件, 测试集: {len(test_flows)} 个文件")

    # 处理训练集
    success_count = 0
    for flow in tqdm(train_flows, desc="处理训练集"):
        try:
            content = read_MFR_bytes(flow)
            if content is None:
                print(f"跳过文件（读取失败）: {flow}")
                continue

            content = np.array([int(content[i:i + 2], 16) for i in range(0, len(content), 2)])
            fh = np.reshape(content, (40, 40))
            fh = np.uint8(fh)
            im = Image.fromarray(fh)

            # 提取类别信息（使用os.path处理Windows路径）
            flow_dir = os.path.dirname(flow)
            class_name = os.path.basename(flow_dir)
            if not class_name or class_name == os.path.basename(flows_pcap_path):
                class_name = "unknown"

            # 清理文件名（特别处理长文件名和特殊字符）
            original_filename = os.path.basename(flow)
            clean_filename = sanitize_filename(original_filename.replace('.pcap', '.png'))

            # 使用正确的路径分隔符
            output_file = os.path.normpath(os.path.join(output_path, "train", class_name, clean_filename))

            # 确保目录存在
            os.makedirs(os.path.dirname(output_file), exist_ok=True)

            # 保存图像
            im.save(output_file)
            success_count += 1

        except Exception as e:
            print(f"处理训练集文件 {flow} 时出错: {e}")
            print(f"尝试创建的文件路径: {output_file}")

    print(f"成功处理 {success_count}/{len(train_flows)} 个训练集文件")

    # 处理测试集
    success_count = 0
    for flow in tqdm(test_flows, desc="处理测试集"):
        try:
            content = read_MFR_bytes(flow)
            if content is None:
                print(f"跳过文件（读取失败）: {flow}")
                continue

            content = np.array([int(content[i:i + 2], 16) for i in range(0, len(content), 2)])
            fh = np.reshape(content, (40, 40))
            fh = np.uint8(fh)
            im = Image.fromarray(fh)

            # 提取类别信息
            flow_dir = os.path.dirname(flow)
            class_name = os.path.basename(flow_dir)
            if not class_name or class_name == os.path.basename(flows_pcap_path):
                class_name = "unknown"

            # 清理文件名
            original_filename = os.path.basename(flow)
            clean_filename = sanitize_filename(original_filename.replace('.pcap', '.png'))

            # 使用正确的路径分隔符
            output_file = os.path.normpath(os.path.join(output_path, "test", class_name, clean_filename))

            # 确保目录存在
            os.makedirs(os.path.dirname(output_file), exist_ok=True)

            # 保存图像
            im.save(output_file)
            success_count += 1

        except Exception as e:
            print(f"处理测试集文件 {flow} 时出错: {e}")
            print(f"尝试创建的文件路径: {output_file}")

    print(f"成功处理 {success_count}/{len(test_flows)} 个测试集文件")
    print(f"处理完成! 输出目录: {output_path}")
    print(f"总共成功处理: {success_count} 个训练集文件 + {success_count} 个测试集文件 = {success_count * 2} 个文件")


def main():
    parser = argparse.ArgumentParser(description='将pcap流量数据转换为MFR图像格式')
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='输入pcap文件目录路径')
    parser.add_argument('--output', '-o', type=str, required=True,
                        help='输出图像文件目录路径')
    parser.add_argument('--train_ratio', '-r', type=float, default=0.67,
                        help='训练集比例 (默认: 0.67)')

    args = parser.parse_args()

    # 规范化路径（移除末尾的斜杠）
    input_path = os.path.normpath(args.input.rstrip('/\\'))
    output_path = os.path.normpath(args.output.rstrip('/\\'))

    # 检查输入目录是否存在
    if not os.path.exists(input_path):
        print(f"错误: 输入目录 {input_path} 不存在!")
        print(f"当前工作目录: {os.getcwd()}")
        print(f"请检查路径是否正确")
        return

    # 运行MFR生成器
    MFR_generator(input_path, output_path, args.train_ratio)


if __name__ == "__main__":
    main()