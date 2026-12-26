"""KV 服务的模块入口；与 impl 中的可导入传输类分离。"""

from ..impl.kv_transport import main


if __name__ == "__main__":
    main()
