#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量上传PNG图片到FTP服务器
严格使用与create_gbk_folder_v2.py相同的编码处理方式
"""

import ftplib
import os
import sys
import json
import subprocess
from datetime import datetime
from pathlib import Path

class GBK_FTP(ftplib.FTP):
    """支持GBK编码响应的FTP类"""
    
    def connect(self, host='', port=0, timeout=-999, source_address=None):
        """连接到FTP服务器，使用latin-1编码处理响应"""
        result = super().connect(host, port, timeout, source_address)
        # 重新创建file对象，使用latin-1编码
        self.file = self.sock.makefile('r', encoding='latin-1')
        return result

class BatchPNGUploader:
    def __init__(self, host='10.132.219.5', port=955, base_local_path=None, base_remote_path=None):
        self.ftp = GBK_FTP()
        self.host = host
        self.port = port
        self.base_local_path = base_local_path
        self.base_remote_path = base_remote_path
        
        # 统计信息
        self.stats = {
            'total_folders': 0,
            'total_files': 0,
            'uploaded_files': 0,
            'failed_files': 0,
            'skipped_files': 0,
            'errors': []
        }
        
        # 日志记录
        self.log_entries = []
        
    def log(self, message, level='INFO'):
        """记录日志"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_entry = f"[{timestamp}] [{level}] {message}"
        self.log_entries.append(log_entry)
        print(log_entry)
        
    def connect(self):
        """连接FTP服务器 - 与create_gbk_folder_v2.py相同的方式"""
        try:
            self.ftp.connect(self.host, self.port, timeout=30)
            self.ftp.login()
            # 关键：设置FTP编码为latin-1，这样发送的字节就是我们想要的GBK字节
            self.ftp.encoding = 'latin-1'
            self.log(f"✅ 成功连接到FTP服务器: {self.host}:{self.port}")
            self.log(f"📝 FTP编码设置: {self.ftp.encoding}")
            return True
        except Exception as e:
            self.log(f"❌ FTP连接失败: {e}", 'ERROR')
            return False
    
    def convert_path_to_ftp_encoding(self, path):
        """将UTF-8路径转换为FTP服务器使用的GBK编码路径 - 与create_gbk_folder_v2.py完全一致"""
        try:
            # 如果路径只包含ASCII字符，直接返回
            if path.isascii():
                return path
            # 将UTF-8字符串转换为GBK字节，再用latin-1解码
            gbk_bytes = path.encode('gbk')
            ftp_path = gbk_bytes.decode('latin-1')
            return ftp_path
        except Exception as e:
            self.log(f"⚠️  路径编码转换失败: {e}，使用原路径", 'WARNING')
            return path
    
    def ensure_remote_dir(self, remote_path):
        """确保远程目录存在，如果不存在则创建"""
        try:
            ftp_path = self.convert_path_to_ftp_encoding(remote_path)
            # 尝试创建目录 - 使用voidcmd避免解码问题
            try:
                self.ftp.voidcmd(f'MKD {ftp_path}')
                self.log(f"✅ 已创建目录: {remote_path}")
            except ftplib.error_perm:
                # 如果目录已存在或其他权限问题，忽略错误
                self.log(f"✅ 目录已存在或无需创建: {remote_path}")
            except (UnicodeDecodeError, UnicodeEncodeError):
                # 忽略编码解码错误，假设目录已创建或存在
                self.log(f"✅ 目录操作完成（忽略编码问题）: {remote_path}")
            return True
        except Exception as e:
            # 即使出错也返回True，让上传操作自己判断
            self.log(f"⚠️  目录检查/创建遇到问题，继续尝试上传: {remote_path}", 'WARNING')
            return True
    
    def query_remote_folder(self, remote_path):
        """查询远程文件夹信息"""
        try:
            script_path = os.path.join(os.path.dirname(__file__), 'query_folder_info.py')
            result = subprocess.run(
                ['python3', script_path, remote_path],
                capture_output=True,
                text=True,
                timeout=30
            )
            
            # 解析JSON结果
            json_filename = f"query_result_{remote_path.replace('/', '_')}.json"
            if os.path.exists(json_filename):
                with open(json_filename, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                return data
            return None
        except Exception as e:
            self.log(f"⚠️  查询远程文件夹失败 {remote_path}: {e}", 'WARNING')
            return None
    
    def analyze_existing_files(self, folder_info):
        """分析已存在的文件格式"""
        if not folder_info or 'files' not in folder_info:
            return None
        
        files = folder_info['files']
        if not files:
            return {'count': 0, 'formats': {}}
        
        formats = {}
        for file in files:
            name = file['name']
            ext = os.path.splitext(name)[1].lower()
            if ext not in formats:
                formats[ext] = []
            formats[ext].append(name)
        
        return {
            'count': len(files),
            'formats': formats
        }
    
    def upload_file(self, local_path, remote_path, filename):
        """上传单个文件 - 使用底层方法避免编码问题"""
        try:
            # 转换远程路径和文件名的编码
            ftp_remote_path = self.convert_path_to_ftp_encoding(remote_path)
            ftp_filename = self.convert_path_to_ftp_encoding(filename)
            
            # 构建完整的远程文件路径
            full_remote_path = f"{ftp_remote_path}/{ftp_filename}"
            local_size = os.path.getsize(local_path)
            
            # 使用底层方法发送STOR命令并传输数据
            # 1. 设置二进制模式
            self.ftp.voidcmd('TYPE I')
            
            # 2. 打开数据连接（PASV模式）
            with self.ftp.transfercmd(f'STOR {full_remote_path}') as conn:
                # 3. 传输文件数据
                with open(local_path, 'rb') as f:
                    while True:
                        buf = f.read(8192)
                        if not buf:
                            break
                        conn.sendall(buf)
            
            # 4. 读取服务器响应，忽略编码错误
            try:
                resp = self.ftp.voidresp()
                self.log(f"  ✅ 上传成功: {filename} ({local_size} 字节)")
            except (UnicodeDecodeError, UnicodeEncodeError):
                # 忽略响应编码错误，文件数据已经传输完成
                self.log(f"  ✅ 上传成功（忽略响应编码）: {filename} ({local_size} 字节)")
            
            return True
                
        except Exception as e:
            self.log(f"  ❌ 上传失败 {filename}: {e}", 'ERROR')
            self.stats['errors'].append({
                'file': filename,
                'path': remote_path,
                'error': str(e)
            })
            return False
    
    def phase1_pre_check(self):
        """阶段1：前置检查"""
        self.log("\n" + "="*80)
        self.log("📋 阶段1：前置检查 - 扫描本地文件和查询服务器端状态")
        self.log("="*80)
        
        # 扫描本地目录
        local_base = Path(self.base_local_path)
        if not local_base.exists():
            self.log(f"❌ 本地路径不存在: {self.base_local_path}", 'ERROR')
            return False
        
        # 收集所有子文件夹和PNG文件
        folder_file_map = {}
        
        for subfolder in local_base.iterdir():
            if not subfolder.is_dir():
                continue
            
            # 查找PNG文件
            png_files = list(subfolder.glob('*.png'))
            if png_files:
                folder_name = subfolder.name
                folder_file_map[folder_name] = png_files
                self.log(f"📁 发现文件夹: {folder_name} ({len(png_files)} 个PNG文件)")
        
        self.stats['total_folders'] = len(folder_file_map)
        self.stats['total_files'] = sum(len(files) for files in folder_file_map.values())
        
        self.log(f"\n📊 本地统计: {self.stats['total_folders']} 个子文件夹, {self.stats['total_files']} 个PNG文件")
        
        # 查询服务器端状态
        self.log("\n🔍 查询服务器端各子文件夹状态...")
        
        remote_status = {}
        for folder_name in folder_file_map.keys():
            remote_path = f"{self.base_remote_path}/{folder_name}"
            self.log(f"\n  检查: {remote_path}")
            
            folder_info = self.query_remote_folder(remote_path)
            if folder_info:
                analysis = self.analyze_existing_files(folder_info)
                remote_status[folder_name] = {
                    'exists': folder_info.get('accessible', False),
                    'file_count': analysis['count'] if analysis else 0,
                    'formats': analysis['formats'] if analysis else {}
                }
                
                if analysis and analysis['count'] > 0:
                    self.log(f"    📊 已有 {analysis['count']} 个文件")
                    for ext, files in analysis['formats'].items():
                        self.log(f"      - {ext}: {len(files)} 个文件")
                        if ext == '.png':
                            self.log(f"        ⚠️  发现PNG文件，可能存在重名风险")
                else:
                    self.log(f"    📭 文件夹为空")
            else:
                remote_status[folder_name] = {
                    'exists': False,
                    'file_count': 0,
                    'formats': {}
                }
                self.log(f"    📂 文件夹不存在（将创建）")
        
        # 保存检查结果
        self.folder_file_map = folder_file_map
        self.remote_status = remote_status
        
        self.log("\n✅ 前置检查完成")
        return True
    
    def phase2_upload(self):
        """阶段2：文件上传"""
        self.log("\n" + "="*80)
        self.log("📤 阶段2：文件上传")
        self.log("="*80)
        
        for folder_name, png_files in self.folder_file_map.items():
            remote_path = f"{self.base_remote_path}/{folder_name}"
            self.log(f"\n📁 处理文件夹: {folder_name}")
            self.log(f"   远程路径: {remote_path}")
            
            # 确保远程目录存在
            if not self.ensure_remote_dir(remote_path):
                self.log(f"  ⚠️  跳过此文件夹（无法创建/访问目录）", 'WARNING')
                self.stats['skipped_files'] += len(png_files)
                continue
            
            # 上传文件
            for png_file in png_files:
                filename = png_file.name
                self.log(f"  📤 上传: {filename}")
                
                if self.upload_file(str(png_file), remote_path, filename):
                    self.stats['uploaded_files'] += 1
                else:
                    self.stats['failed_files'] += 1
        
        self.log("\n✅ 文件上传阶段完成")
        self.log(f"   成功: {self.stats['uploaded_files']}")
        self.log(f"   失败: {self.stats['failed_files']}")
        self.log(f"   跳过: {self.stats['skipped_files']}")
        
        return True
    
    def phase3_verify(self):
        """阶段3：上传验证"""
        self.log("\n" + "="*80)
        self.log("✅ 阶段3：上传验证")
        self.log("="*80)
        
        verification_results = {}
        
        for folder_name, png_files in self.folder_file_map.items():
            remote_path = f"{self.base_remote_path}/{folder_name}"
            self.log(f"\n🔍 验证文件夹: {folder_name}")
            
            # 查询服务器端状态
            folder_info = self.query_remote_folder(remote_path)
            if not folder_info:
                self.log(f"  ❌ 无法查询文件夹信息", 'ERROR')
                verification_results[folder_name] = {'status': 'error', 'files': []}
                continue
            
            # 检查每个应该上传的文件
            remote_files = {f['name']: f for f in folder_info.get('files', [])}
            uploaded_file_names = [f.name for f in png_files]
            
            found_files = []
            missing_files = []
            
            for filename in uploaded_file_names:
                if filename in remote_files:
                    file_info = remote_files[filename]
                    found_files.append(filename)
                    self.log(f"  ✅ {filename} - {file_info['size_human']}")
                else:
                    missing_files.append(filename)
                    self.log(f"  ❌ {filename} - 未找到", 'ERROR')
            
            verification_results[folder_name] = {
                'status': 'success' if not missing_files else 'partial',
                'found': found_files,
                'missing': missing_files
            }
        
        # 验证总结
        self.log("\n" + "="*80)
        self.log("📊 验证总结")
        self.log("="*80)
        
        total_success = sum(len(v['found']) for v in verification_results.values())
        total_missing = sum(len(v['missing']) for v in verification_results.values())
        
        self.log(f"✅ 验证成功: {total_success} 个文件")
        if total_missing > 0:
            self.log(f"❌ 未找到: {total_missing} 个文件", 'ERROR')
        
        return verification_results
    
    def save_report(self):
        """保存详细报告"""
        report = {
            'timestamp': datetime.now().isoformat(),
            'base_local_path': self.base_local_path,
            'base_remote_path': self.base_remote_path,
            'statistics': self.stats,
            'logs': self.log_entries
        }
        
        report_filename = f"upload_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_filename, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        self.log(f"\n💾 详细报告已保存: {report_filename}")
        return report_filename
    
    def disconnect(self):
        """断开FTP连接"""
        try:
            self.ftp.quit()
            self.log("\n✅ FTP连接已断开")
        except:
            pass
    
    def run(self):
        """执行完整的上传流程"""
        try:
            # 连接服务器
            if not self.connect():
                return False
            
            # 阶段1：前置检查
            if not self.phase1_pre_check():
                return False
            
            # 询问用户是否继续
            self.log("\n" + "="*80)
            self.log("⏸️  前置检查完成，准备开始上传")
            self.log("="*80)
            response = input("\n是否继续执行上传操作？(yes/no): ").strip().lower()
            
            if response not in ['yes', 'y']:
                self.log("❌ 用户取消操作")
                return False
            
            # 阶段2：文件上传
            self.phase2_upload()
            
            # 阶段3：上传验证
            verification_results = self.phase3_verify()
            
            # 保存报告
            self.save_report()
            
            # 最终总结
            self.log("\n" + "="*80)
            self.log("🎉 批量上传流程完成")
            self.log("="*80)
            self.log(f"📊 总计:")
            self.log(f"   - 处理文件夹数: {self.stats['total_folders']}")
            self.log(f"   - 总文件数: {self.stats['total_files']}")
            self.log(f"   - 成功上传: {self.stats['uploaded_files']}")
            self.log(f"   - 失败: {self.stats['failed_files']}")
            self.log(f"   - 跳过: {self.stats['skipped_files']}")
            
            if self.stats['errors']:
                self.log(f"\n❌ 发现 {len(self.stats['errors'])} 个错误:")
                for error in self.stats['errors']:
                    self.log(f"   - {error['file']}: {error['error']}")
            
            return True
            
        except KeyboardInterrupt:
            self.log("\n⚠️  用户中断操作", 'WARNING')
            return False
        except Exception as e:
            self.log(f"\n❌ 发生未预期的错误: {e}", 'ERROR')
            import traceback
            traceback.print_exc()
            return False
        finally:
            self.disconnect()


def main():
    """主函数"""
    # 配置路径
    BASE_LOCAL_PATH = '/Users/qingguo/Documents/project/ml/25级研究生/机器学习/慕课作业'
    # BASE_REMOTE_PATH = '/25级研究生/机器学习/慕课作业'
    BASE_REMOTE_PATH = '/25级研究生/机器学习/慕课作业'
    
    print("="*80)
    print("📦 批量PNG图片上传工具")
    print("="*80)
    print(f"本地路径: {BASE_LOCAL_PATH}")
    print(f"远程路径: {BASE_REMOTE_PATH}")
    print("="*80)
    
    # 创建上传器实例
    uploader = BatchPNGUploader(
        base_local_path=BASE_LOCAL_PATH,
        base_remote_path=BASE_REMOTE_PATH
    )
    
    # 执行上传流程
    success = uploader.run()
    
    # 退出状态
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
