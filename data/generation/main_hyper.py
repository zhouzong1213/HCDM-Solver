#!/usr/bin/env python3

import argparse
import pathlib
import logzero
from logzero import logger
from filelock import FileLock
cuda_devices = []
got_devices_from_folder = False

def _set_loglevel(loglevel):
    if loglevel == "DEBUG":
        logzero.loglevel(logzero.DEBUG)
    elif loglevel == "INFO":
        logzero.loglevel(logzero.INFO)
    elif loglevel == "WARNING":
        logzero.loglevel(logzero.WARNING)
    elif loglevel == "ERROR":
        logzero.loglevel(logzero.ERROR)
    else:
        logger.warning(f"Unknown loglevel {loglevel}, ignoring.")

# def _obtain_cuda_devices(number_of_devices, path: pathlib.Path):
#     lock_file: pathlib.Path = path / ".lock"
#     if not lock_file.exists():
#         raise ValueError(f"Invalid GPU directory, lock_file {lock_file} does not exist. Exiting")
#     lock = FileLock(lock_file)
#     gpus = []
#     with lock:
#         for i in range(number_of_devices):
#             available_gpus = list(path.rglob("*.gpu"))
#             if not available_gpus:
#                 raise Exception("No GPU available! This should never happen.")
#             selected_gpu: pathlib.PosixPath = available_gpus[0]
#             selected_gpu.unlink()
#             gpus.append(int(selected_gpu.stem))
#     return gpus

def _release_cuda_devices(cuda_devices, path: pathlib.Path):
    for cuda_device in cuda_devices:
        gpu_file = path / (str(cuda_device) + ".gpu")
        gpu_file.touch(exist_ok=True)

def _data_generation(args):
    if args.type == "hypergraph":
        from data_generation.hypergraph import HyperGraphGenerator, RandomHypergraph
        graph_generator = RandomHypergraph(args.min_n, args.max_n, args.min_m, args.max_m, args.min_d, args.max_d)
        # from data_generation.hypergraph1 import HyperGraphGenerator, RandomHypergraph
        # graph_generator = RandomHypergraph(args.min_n, args.max_n, args.min_m, args.max_m, args.min_d, args.max_d, args.max_attempts)
        gen = HyperGraphGenerator(args.output_folder, graph_generator, num_graphs=args.num_graphs)

    else:
        raise ValueError(f"Unsupported data type: {args.type}")

    gen.generate(gen_labels=args.gen_labels, weighted=args.weighted)  # 执行数据生成过程

def main(args):
    _set_loglevel(args.loglevel)

    if args.operation == "gendata":
        _data_generation(args)
    else:
        logger.error(f"Unknown operation: {args.operation}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Testbench for MIS solvers.")
    subparsers = parser.add_subparsers(help='sub-command help', dest="operation")
    parser.add_argument("--loglevel", type=str, action="store", default="DEBUG", choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="Verbosity of logging (DEBUG/INFO/WARNING/ERROR)")# 添加日志级别参数，用于控制日志输出的详细程度
    parser.add_argument("--self_loops", action="store_true", default=False, help="Enable self loops addition (in input data) for GCN-based model.")
    data_gen_parser = subparsers.add_parser("gendata", help="Generate input data")
    data_gen_parser.add_argument("type", type=str, help="Which data should be generated", default="hypergraph")
    data_gen_parser.add_argument("--gen_labels", action="store_true", default=False, help="If enabled, generate labels for graphs using Gurobi.")
    data_gen_parser.add_argument("--weighted", action="store_true", default=False, help="If enabled, generate random vertex weights.")
    # data_gen_parser.add_argument("--model", type=str, help="[For type = random] Which random graph model should be used", choices=["er", "ba", "hk", "ws", "hrg"], default=None)
    data_gen_parser.add_argument("--min_n", type=int, help="[For type = random] Minimum number of nodes in the random graph", default=1000)
    data_gen_parser.add_argument("--max_n", type=int, help="[For type = random] Maximum number of nodes in the random graph", default=1000)
    data_gen_parser.add_argument("--min_m", type=int, help="[For type = random] Minimum number of layers in the random graph", default=1500) # node*1.5,real1.2
    data_gen_parser.add_argument("--max_m", type=int, help="[For type = random] Maximum number of layers in the random graph", default=2000) # node*2，raa1.5

    data_gen_parser.add_argument("--min_d", type=int, help="[For type = random] Minimum node degree in the random graph", default=1)
    data_gen_parser.add_argument("--max_d", type=int, help="[For type = random] Maximum node degree in the random graph", default=9)
    # data_gen_parser.add_argument("output_folder", type=pathlib.Path, action="store")
    data_gen_parser.add_argument("output_folder", type=pathlib.Path, help="Output folder for generated data")
    data_gen_parser.add_argument("--num_graphs", type=int, help="[For type = random] How many graphs to generate", default=10)

    # args = parser.parse_args(args=["gendata", "hypergraph", str(data_gen_parser.get_default("output_folder"))])
    # args.output_folder.mkdir(parents=True, exist_ok=True)
    # 解析命令行输入的参数
    args = parser.parse_args()
    # 创建输出文件夹
    args.output_folder.mkdir(parents=True, exist_ok=True)

    try: # 执行主程序，处理键盘中断异常
        main(args)
    except KeyboardInterrupt:
        pass
    finally:
        if got_devices_from_folder:
            logger.info("Releasing cuda devices.")
            _release_cuda_devices(cuda_devices, args.cuda_device_folder)
