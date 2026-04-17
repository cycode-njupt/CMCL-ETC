import os
import json
from scapy.all import rdpcap, IP
from scapy.layers.tls.all import TLS
from scapy.layers.tls.handshake import TLSClientHello, TLSServerHello
import random
from scapy.all import rdpcap, Ether, IP
from scapy.layers.inet import UDP, TCP, IP
from scapy.layers.tls.all import TLS
from scapy.layers.tls.handshake import TLSClientHello, TLSServerHello


def safe_haslayer(pkt, layer):
    """安全检查数据包是否包含指定层"""
    try:
        return pkt.haslayer(layer)
    except TypeError:
        return False


def extract_flow_features(pcap_file):
    """
    从pcap文件中提取单个双向流的特征，包括TLS握手信息
    """
    try:
        packets = rdpcap(pcap_file)
        if len(packets) == 0:
            return None
    except Exception as e:
        print(f"读取pcap文件失败: {e}")
        return None

    # 使用安全的层检查方法
    ip_packets = [pkt for pkt in packets if safe_haslayer(pkt, IP)]

    if not ip_packets:
        return None

    # 找到第一个有IP层的数据包来确定客户端和服务器
    try:
        first_ip_packet = ip_packets[0]
        client_ip = first_ip_packet[IP].src
        server_ip = first_ip_packet[IP].dst
    except Exception as e:
        print(f"提取IP信息失败: {e}")
        return None

    # 按时间排序数据包
    ip_packets.sort(key=lambda x: x.time)

    # 初始化统计变量
    bytes_out = 0
    bytes_in = 0
    num_pkts_out = 0
    num_pkts_in = 0
    fwd_times = []
    bwd_times = []
    all_times = []
    inter_arrival_times = []
    out_ids = []
    in_ids = []
    out_ttl = None
    in_ttl = None
    packets_list = []

    # TLS握手信息变量
    tls_info = {}
    srlt = []

    # 处理每个数据包
    prev_time = ip_packets[0].time
    for i, pkt in enumerate(ip_packets):
        try:
            pkt_len = len(pkt)
            direction = ">" if pkt[IP].src == client_ip else "<"

            if i == 0:
                ipt = 4294967295
            else:
                ipt = int((pkt.time - prev_time) * 1000)

            if i < 5:
                packets_list.append({
                    "b": int(pkt_len),
                    "dir": direction,
                    "ipt": int(ipt)
                })

            if direction == ">":
                bytes_out += pkt_len
                num_pkts_out += 1
                fwd_times.append(float(pkt.time))
                if IP in pkt:
                    out_ids.append(int(pkt[IP].id))
                    if out_ttl is None:
                        out_ttl = int(pkt[IP].ttl)
            else:
                bytes_in += pkt_len
                num_pkts_in += 1
                bwd_times.append(float(pkt.time))
                if IP in pkt:
                    in_ids.append(int(pkt[IP].id))
                    if in_ttl is None:
                        in_ttl = int(pkt[IP].ttl)

            all_times.append(float(pkt.time))
            if i > 0:
                inter_arrival_times.append(float(ipt))
            prev_time = pkt.time

            # 提取TLS握手信息（移除c_random、s_random和scs字段）
            if safe_haslayer(pkt, TLS):
                try:
                    if safe_haslayer(pkt, TLSClientHello):
                        client_hello = pkt[TLSClientHello]
                        if 'c_version' not in tls_info:
                            if hasattr(client_hello, 'version'):
                                tls_info['c_version'] = int(client_hello.version)
                            else:
                                tls_info['c_version'] = 0

                    elif safe_haslayer(pkt, TLSServerHello):
                        server_hello = pkt[TLSServerHello]
                        if 's_version' not in tls_info:
                            if hasattr(server_hello, 'version'):
                                tls_info['s_version'] = int(server_hello.version)
                            else:
                                tls_info['s_version'] = 0

                        if hasattr(server_hello, 'ext'):
                            s_extensions = []
                            for ext in server_hello.ext:
                                if hasattr(ext, 'type') and hasattr(ext, 'data'):
                                    s_extensions.append({
                                        "kind": int(ext.type),
                                        "data": ext.data.hex()
                                    })
                            if s_extensions:
                                tls_info['s_extensions'] = s_extensions

                    tls_record = {
                        "b": int(pkt_len),
                        "dir": direction,
                        "ipt": int(ipt),
                        "tp": int(pkt[TLS].type) if hasattr(pkt[TLS], 'type') else 0
                    }

                    if hasattr(pkt[TLS], 'msg'):
                        for msg in pkt[TLS].msg:
                            if hasattr(msg, 'msgtype'):
                                if 'hs_types' not in tls_record:
                                    tls_record['hs_types'] = []
                                tls_record['hs_types'].append(int(msg.msgtype))

                                if hasattr(msg, 'len'):
                                    if 'hs_lens' not in tls_record:
                                        tls_record['hs_lens'] = []
                                    tls_record['hs_lens'].append(int(msg.len))

                    srlt.append(tls_record)

                except Exception:
                    pass
        except Exception as e:
            print(f"处理数据包时出错: {e}")
            continue

    if srlt:
        tls_info['srlt'] = srlt

    # 计算新增特征
    fwd_iat_total = 0.0
    if len(fwd_times) > 1:
        for i in range(1, len(fwd_times)):
            fwd_iat_total += (fwd_times[i] - fwd_times[i - 1]) * 1000

    bwd_iat_total = 0.0
    if len(bwd_times) > 1:
        for i in range(1, len(bwd_times)):
            bwd_iat_total += (bwd_times[i] - bwd_times[i - 1]) * 1000

    duration = float(ip_packets[-1].time - ip_packets[0].time)
    flow_bytes_s = (bytes_out + bytes_in) / duration if duration > 0 else 0.0

    idle_min = int(min(inter_arrival_times)) if inter_arrival_times else 0
    idle_max = int(max(inter_arrival_times)) if inter_arrival_times else 0

    # 时间标准化：将持续时间转换为毫秒并取整
    duration_ms = int(duration * 1000)

    flow_data = {
        "bytes_out": int(bytes_out),
        "num_pkts_out": int(num_pkts_out),
        "bytes_in": int(bytes_in),
        "num_pkts_in": int(num_pkts_in),
        "packets": packets_list,
        "ip": {
            "out": {
                "ttl": int(out_ttl) if out_ttl is not None else None,
                "id": [int(id_val) for id_val in out_ids]
            },
            "in": {
                "ttl": int(in_ttl) if in_ttl is not None else None,
                "id": [int(id_val) for id_val in in_ids]
            }
        },
        "Fwd IAT Total": float(fwd_iat_total),
        "Bwd IAT Total": float(bwd_iat_total),
        "Flow Bytes/s": float(flow_bytes_s),
        "Idle Min": int(idle_min),
        "Idle Max": int(idle_max),
        "duration_ms": duration_ms  # 添加流持续时间（毫秒）
    }

    if tls_info:
        flow_data["tls"] = tls_info

    return flow_data


def create_multimodal_sample(pcap_file, image_dir):
    """
    创建多模态样本，包含网络特征和图像路径
    """
    # 提取标签（上级目录名）
    label = os.path.basename(os.path.dirname(pcap_file))

    # 提取网络特征
    flow_feature = extract_flow_features(pcap_file)
    if not flow_feature:
        return None

    # 构建对应的图片路径
    pcap_filename = os.path.basename(pcap_file)
    image_filename = os.path.splitext(pcap_filename)[0] + ".png"
    image_path = os.path.join(image_dir, label, image_filename)

    # 将路径中的反斜杠统一替换为正斜杠
    image_path = image_path.replace('\\', '/')

    # 添加指定的前缀
    full_image_path = f"/home/hpclp/disk/CSh/LLaMA-Factory-MultiModal/{image_path}"

    # 创建特征字符串 - 不使用引号，不使用换行符，字段间用逗号分隔
    feature_parts = []

    # 添加基本特征
    feature_parts.append(f"bytes_out:{flow_feature['bytes_out']}")
    feature_parts.append(f"num_pkts_out:{flow_feature['num_pkts_out']}")
    feature_parts.append(f"bytes_in:{flow_feature['bytes_in']}")
    feature_parts.append(f"num_pkts_in:{flow_feature['num_pkts_in']}")

    # 添加packets列表
    packets_str = ",".join([f"b:{p['b']},dir:{p['dir']},ipt:{p['ipt']}" for p in flow_feature['packets']])
    feature_parts.append(f"packets:[{packets_str}]")

    # 添加IP信息
    ip_out = flow_feature['ip']['out']
    ip_in = flow_feature['ip']['in']
    feature_parts.append(f"ip_out_ttl:{ip_out['ttl']}")
    feature_parts.append(f"ip_out_id:{','.join(map(str, ip_out['id']))}")
    feature_parts.append(f"ip_in_ttl:{ip_in['ttl']}")
    feature_parts.append(f"ip_in_id:{','.join(map(str, ip_in['id']))}")

    # 添加其他特征
    feature_parts.append(f"Fwd_IAT_Total:{flow_feature['Fwd IAT Total']}")
    feature_parts.append(f"Bwd_IAT_Total:{flow_feature['Bwd IAT Total']}")
    feature_parts.append(f"Flow_Bytes_s:{flow_feature['Flow Bytes/s']}")
    feature_parts.append(f"Idle_Min:{flow_feature['Idle Min']}")
    feature_parts.append(f"Idle_Max:{flow_feature['Idle Max']}")
    feature_parts.append(f"duration_ms:{flow_feature['duration_ms']}")

    # 添加TLS信息（如果存在）
    if "tls" in flow_feature:
        tls = flow_feature["tls"]
        if "c_version" in tls:
            feature_parts.append(f"tls_c_version:{tls['c_version']}")
        if "s_version" in tls:
            feature_parts.append(f"tls_s_version:{tls['s_version']}")
        if "s_extensions" in tls:
            s_ext_str = ",".join([f"kind:{e['kind']},data:{e['data']}" for e in tls['s_extensions']])
            feature_parts.append(f"tls_s_extensions:[{s_ext_str}]")
        if "srlt" in tls:
            srlt_str = ",".join([f"b:{r['b']},dir:{r['dir']},ipt:{r['ipt']},tp:{r['tp']}" for r in tls['srlt']])
            feature_parts.append(f"tls_srlt:[{srlt_str}]")

    # 将所有特征部分连接成一个字符串，用逗号分隔
    feature_str = ",".join(feature_parts)

    # 创建多模态样本
    converted_item = {
        "messages": [
            {
                "content": f"<image>\n{feature_str}",
                "role": "user"
            },
            {
                "content": label,
                "role": "assistant"
            }
        ],
        "images": [full_image_path]  # 使用修改后的图片路径
    }

    return converted_item


def process_all_pcaps(data_dir, image_dir, output_file):
    """
    处理所有PCAP文件并保存为JSON格式
    """
    # 收集所有PCAP文件路径
    pcap_files = []
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.endswith(".pcap"):
                pcap_files.append(os.path.join(root, file))

    print(f"找到 {len(pcap_files)} 个PCAP文件")

    # 处理每个文件并收集结果
    success_count = 0
    fail_count = 0
    all_samples = []  # 存储所有样本的列表

    for i, pcap_file in enumerate(pcap_files):
        try:
            sample = create_multimodal_sample(pcap_file, image_dir)
            if sample:
                all_samples.append(sample)
                success_count += 1
            else:
                fail_count += 1
                print(f"跳过文件: {pcap_file} (特征提取失败)")
        except Exception as e:
            fail_count += 1
            print(f"处理文件失败: {pcap_file}, 错误: {e}")

        # 打印进度
        if (i + 1) % 100 == 0:
            print(f"已处理 {i + 1}/{len(pcap_files)} 个文件, 成功: {success_count}, 失败: {fail_count}")

    # 随机打乱样本
    random.shuffle(all_samples)

    # 按8:2划分训练集和测试集
    split_index = int(len(all_samples) * 0.8)
    train_samples = all_samples[:split_index]
    test_samples = all_samples[split_index:]

    # 生成训练集文件名和测试集文件名
    base_name = os.path.splitext(output_file)[0]  # 去掉扩展名
    train_output_file = f"{base_name}_train.json"
    test_output_file = f"{base_name}_test.json"

    # 保存训练集
    with open(train_output_file, "w") as f:
        json.dump(train_samples, f, indent=2)

    # 保存测试集
    with open(test_output_file, "w") as f:
        json.dump(test_samples, f, indent=2)

    print(f"处理完成, 成功: {success_count}, 失败: {fail_count}")
    print(f"训练集保存到 {train_output_file} ({len(train_samples)} 个样本)")
    print(f"测试集保存到 {test_output_file} ({len(test_samples)} 个样本)")


if __name__ == "__main__":
    # 配置路径
    DATA_DIR = "F:\CSTNET-TLS 1.3\CSTNET-TLS"  # PCAP文件根目录
    IMAGE_DIR = "data/CSTNET-TLS"  # 图片文件根目录
    OUTPUT_FILE = "dataset_TLS.json"  # 输出文件基本名

    # 处理所有PCAP文件，将输出两个文件
    process_all_pcaps(DATA_DIR, IMAGE_DIR, OUTPUT_FILE)