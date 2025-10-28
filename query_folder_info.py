#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件夹信息查询脚本 - 接受路径参数并打印文件夹详细信息
"""

import ftplib
import json
import sys
from datetime import datetime

class FolderInfoQuery:
    def __init__(self, host='10.132.219.5', port=955):
        self.ftp = ftplib.FTP()
        self.host = host
        self.port = port
        
    def connect(self):
        """连接FTP服务器"""
        try:
            self.ftp.connect(self.host, self.port, timeout=30)
            self.ftp.login()
            # 设置编码为latin-1，保留原始字节不被错误解码
            self.ftp.encoding = 'latin-1'
            print(f"✅ 成功连接到FTP服务器: {self.host}:{self.port}")
            print(f"📝 FTP编码设置: {self.ftp.encoding}")
            return True
        except Exception as e:
            print(f"❌ FTP连接失败: {e}")
            return False
    
    def convert_path_to_ftp_encoding(self, path):
        """将UTF-8路径转换为FTP服务器使用的GBK编码路径"""
        try:
            # 如果路径只包含ASCII字符，直接返回
            if path.isascii():
                return path
            # 将UTF-8字符串转换为GBK字节，再用latin-1解码
            gbk_bytes = path.encode('gbk')
            ftp_path = gbk_bytes.decode('latin-1')
            return ftp_path
        except Exception as e:
            print(f"⚠️  路径编码转换失败: {e}，使用原路径")
            return path
    
    def get_raw_directory_listing(self, path):
        """获取原始目录列表数据（使用retrlines方法）"""
        try:
            print(f"📂 正在获取目录列表: {path}")
            
            # 使用retrlines获取目录列表（这会尝试用latin-1编码）
            lines = []
            self.ftp.retrlines(f'LIST {path}', lines.append)
            
            # 将列表转换为字节数据，保留原始编码
            # retrlines返回的是latin-1解码后的字符串，我们需要恢复原始字节
            raw_data = '\r\n'.join(lines).encode('latin-1')
            
            print(f"📊 原始数据长度: {len(raw_data)} 字节，共 {len(lines)} 行")
            return raw_data
            
        except Exception as e:
            print(f"❌ 获取目录列表失败: {path} - {e}")
            return None
    
    def parse_directory_entry(self, entry):
        """解析目录条目"""
        try:
            parts = entry.split()
            if len(parts) >= 9:
                permissions = parts[0]
                size = int(parts[4]) if parts[4].isdigit() else 0
                name = ' '.join(parts[8:])
                
                return {
                    'permissions': parts[0],
                    'links': parts[1],
                    'owner': parts[2],
                    'group': parts[3],
                    'size': size,
                    'size_human': self.format_size(size),
                    'month': parts[5],
                    'day': parts[6],
                    'time': parts[7],
                    'name': name,
                    'type': 'directory' if permissions.startswith('d') else 'file'
                }
        except Exception as e:
            return {'raw_entry': entry, 'parse_error': str(e)}
        
        return None
    
    def format_size(self, size):
        """格式化文件大小"""
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size < 1024.0:
                return f"{size:.1f}{unit}"
            size /= 1024.0
        return f"{size:.1f}TB"
    
    def query_folder_info(self, folder_path):
        """查询文件夹信息"""
        try:
            print(f"\n{'='*60}")
            print(f"🔍 查询路径: {folder_path}")
            print(f"{'='*60}")
            
            # 转换路径编码
            ftp_path = self.convert_path_to_ftp_encoding(folder_path)
            if ftp_path != folder_path:
                print(f"📝 转换后的FTP路径: {repr(ftp_path)}")
            
            # 1. 首先尝试访问该路径
            try:
                self.ftp.cwd(ftp_path)
                print(f"✅ 成功访问路径: {folder_path}")
                self.ftp.cwd('/')  # 返回根目录
                path_accessible = True
            except Exception as e:
                print(f"❌ 无法访问路径: {folder_path}")
                print(f"   错误信息: {e}")
                path_accessible = False
            
            # 2. 获取目录内容
            raw_data = self.get_raw_directory_listing(ftp_path)
            if not raw_data:
                print("❌ 无法获取目录内容")
                return {
                    'path': folder_path,
                    'accessible': path_accessible,
                    'error': '无法获取目录内容',
                    'folders': [],
                    'files': [],
                    'total_items': 0,
                    'query_time': datetime.now().isoformat()
                }
            
            # 3. 解码数据
            decoded_data = None
            encodings = ['gbk', 'gb2312', 'gb18030', 'iso-8859-1', 'utf-8']
            used_encoding = None
            
            for encoding in encodings:
                try:
                    decoded_data = raw_data.decode(encoding, errors='ignore')
                    used_encoding = encoding
                    print(f"✅ 使用 {encoding} 编码成功解码")
                    break
                except Exception as e:
                    print(f"❌ {encoding} 编码失败: {e}")
                    continue
            
            if not decoded_data:
                print("⚠️  所有编码尝试失败，使用UTF-8强制解码")
                decoded_data = raw_data.decode('utf-8', errors='ignore')
                used_encoding = 'utf-8 (强制)'
            
            # 4. 解析目录条目
            entries = decoded_data.split('\r\n')
            folders = []
            files = []
            
            for entry in entries:
                entry = entry.strip()
                if not entry or entry.startswith('total'):
                    continue
                    
                parsed = self.parse_directory_entry(entry)
                if parsed:
                    if parsed['type'] == 'directory':
                        folders.append(parsed)
                    elif parsed['type'] == 'file':
                        files.append(parsed)
            
            # 5. 打印详细信息
            print(f"\n📊 路径信息:")
            print(f"   路径: {folder_path}")
            print(f"   可访问: {'✅ 是' if path_accessible else '❌ 否'}")
            print(f"   编码: {used_encoding}")
            print(f"   原始数据长度: {len(raw_data)} 字节")
            
            print(f"\n📁 子文件夹 ({len(folders)}个):")
            if folders:
                for i, folder in enumerate(folders[:100]):  # 显示前10个
                    print(f"   {i+1}. {folder['name']} (权限: {folder['permissions']})")
                if len(folders) > 100:
                    print(f"   ... 还有 {len(folders) - 100} 个子文件夹")
            else:
                print("   无子文件夹")
            
            print(f"\n📄 文件 ({len(files)}个):")
            if files:
                for i, file in enumerate(files[:100]):  # 显示前10个
                    print(f"   {i+1}. {file['name']} (大小: {file['size_human']}, 权限: {file['permissions']})")
                if len(files) > 100:
                    print(f"   ... 还有 {len(files) - 100} 个文件")
            else:
                print("   无文件")
            
            print(f"\n📈 统计信息:")
            print(f"   总项目数: {len(folders) + len(files)}")
            print(f"   子文件夹数: {len(folders)}")
            print(f"   文件数: {len(files)}")
            
            # 6. 返回结果
            result = {
                'path': folder_path,
                'accessible': path_accessible,
                'encoding_used': used_encoding,
                'raw_data_length': len(raw_data),
                'folders': folders,
                'files': files,
                'total_items': len(folders) + len(files),
                'folder_count': len(folders),
                'file_count': len(files),
                'query_time': datetime.now().isoformat()
            }
            
            return result
            
        except Exception as e:
            print(f"❌ 查询过程出错: {e}")
            import traceback
            traceback.print_exc()
            return {
                'path': folder_path,
                'accessible': False,
                'error': str(e),
                'folders': [],
                'files': [],
                'total_items': 0,
                'query_time': datetime.now().isoformat()
            }
    
    def disconnect(self):
        """断开FTP连接"""
        try:
            self.ftp.quit()
            print("\n✅ FTP连接已断开")
        except:
            pass

def main():
    """主函数"""
    if len(sys.argv) != 2:
        print("用法: python query_folder_info.py <文件夹路径>")
        print("示例: python query_folder_info.py '/以往学期'")
        print("示例: python query_folder_info.py '/testfolder/以往学期'")
        sys.exit(1)
    
    folder_path = sys.argv[1]
    
    query = FolderInfoQuery()
    
    try:
        # 连接服务器
        if not query.connect():
            sys.exit(1)
        
        # 查询文件夹信息
        result = query.query_folder_info(folder_path)
        
        # 保存结果到文件（可选）
        if result:
            import json
            filename = f"query_result_{folder_path.replace('/', '_')}.json"
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(f"\n💾 详细结果已保存至: {filename}")
        
    finally:
        query.disconnect()

if __name__ == '__main__':
    main()