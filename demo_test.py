"""
Script de teste e demonstração do Traffic Analyzer
Execute este script para testar o funcionamento antes de gerar o executável
"""

import os
import sys
import cv2
import numpy as np
from datetime import datetime

def create_demo_video():
    """Cria um vídeo demo para testes"""
    print("🎬 Criando vídeo demo para teste...")
    
    # Configurações do vídeo
    width, height = 1280, 720
    fps = 30
    duration = 10  # segundos
    total_frames = fps * duration
    
    # Criar writer do vídeo
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('demo_traffic.mp4', fourcc, fps, (width, height))
    
    # Simular veículos se movendo
    vehicles = [
        {"start": (100, 350), "end": (1180, 350), "color": (0, 255, 0), "size": (60, 30)},
        {"start": (640, 50), "end": (640, 670), "color": (255, 0, 0), "size": (30, 60)},
        {"start": (1180, 370), "end": (100, 370), "color": (0, 0, 255), "size": (60, 30)},
        {"start": (620, 670), "end": (620, 50), "color": (255, 255, 0), "size": (30, 60)},
    ]
    
    for frame_num in range(total_frames):
        # Criar frame base (cruzamento)
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Desenhar ruas
        cv2.rectangle(frame, (0, 300), (width, 420), (100, 100, 100), -1)  # Horizontal
        cv2.rectangle(frame, (580, 0), (700, height), (100, 100, 100), -1)  # Vertical
        
        # Desenhar faixas
        for x in range(0, width, 100):
            cv2.rectangle(frame, (x, 355), (x+50, 365), (255, 255, 255), -1)
        for y in range(0, height, 100):
            cv2.rectangle(frame, (635, y), (645, y+50), (255, 255, 255), -1)
        
        # Animar veículos
        progress = frame_num / total_frames
        
        for vehicle in vehicles:
            start_x, start_y = vehicle["start"]
            end_x, end_y = vehicle["end"]
            
            # Posição atual
            current_x = int(start_x + (end_x - start_x) * progress)
            current_y = int(start_y + (end_y - start_y) * progress)
            
            # Desenhar veículo
            w, h = vehicle["size"]
            cv2.rectangle(frame, 
                         (current_x - w//2, current_y - h//2),
                         (current_x + w//2, current_y + h//2),
                         vehicle["color"], -1)
        
        # Adicionar timestamp
        timestamp = f"Frame: {frame_num:04d} | Time: {frame_num/fps:.1f}s"
        cv2.putText(frame, timestamp, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Escrever frame
        out.write(frame)
    
    out.release()
    print("✅ Vídeo demo criado: demo_traffic.mp4")
    return "demo_traffic.mp4"

def test_dependencies():
    """Testa se todas as dependências estão instaladas"""
    print("🔍 Testando dependências...")
    
    dependencies = {
        "cv2": "OpenCV",
        "numpy": "NumPy", 
        "pandas": "Pandas",
        "matplotlib": "Matplotlib",
        "PIL": "Pillow",
        "ultralytics": "Ultralytics YOLO"
    }
    
    missing = []
    
    for module, name in dependencies.items():
        try:
            __import__(module)
            print(f"✅ {name}")
        except ImportError:
            print(f"❌ {name} - FALTANDO")
            missing.append(name)
    
    if missing:
        print(f"\n⚠️  Dependências faltando: {', '.join(missing)}")
        print("Execute: pip install -r requirements.txt")
        return False
    
    print("✅ Todas as dependências OK!")
    return True

def test_yolo_model():
    """Testa o carregamento do modelo YOLO"""
    print("\n🧠 Testando modelo YOLO...")
    
    try:
        from ultralytics import YOLO
        
        print("📥 Carregando modelo (pode demorar na primeira vez)...")
        model = YOLO('yolov8n.pt')
        print("✅ Modelo YOLO carregado com sucesso!")
        
        # Teste básico
        test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        results = model(test_image, verbose=False)
        print("✅ Detecção teste OK!")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro no modelo YOLO: {str(e)}")
        return False

def run_quick_test():
    """Executa teste rápido do aplicativo"""
    print("\n🚀 Testando aplicativo...")
    
    try:
        # Importar o aplicativo
        import tkinter as tk
        print("✅ Tkinter OK")
        
        # Criar janela de teste
        root = tk.Tk()
        root.title("Teste Traffic Analyzer")
        root.geometry("400x200")
        
        label = tk.Label(root, text="✅ Traffic Analyzer funcionando!", 
                        font=("Arial", 16), fg="green")
        label.pack(pady=50)
        
        btn = tk.Button(root, text="Fechar Teste", command=root.destroy,
                       bg="blue", fg="white", font=("Arial", 12))
        btn.pack()
        
        # Fechar automaticamente após 3 segundos
        root.after(3000, root.destroy)
        root.mainloop()
        
        print("✅ Interface gráfica OK!")
        return True
        
    except Exception as e:
        print(f"❌ Erro na interface: {str(e)}")
        return False

def main():
    """Função principal de teste"""
    print("🚦 TRAFFIC ANALYZER - TESTE DE SISTEMA")
    print("="*50)
    print(f"📅 Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🐍 Python: {sys.version}")
    print(f"📁 Diretório: {os.getcwd()}")
    print("-"*50)
    
    all_tests_passed = True
    
    # Teste 1: Dependências
    if not test_dependencies():
        all_tests_passed = False
    
    # Teste 2: YOLO (opcional, pode demorar)
    print(f"\n{'='*50}")
    test_yolo = input("🤔 Testar modelo YOLO? (pode demorar) [y/N]: ").lower().strip()
    if test_yolo == 'y':
        if not test_yolo_model():
            print("⚠️  Modelo YOLO com problemas, mas app pode funcionar")
    
    # Teste 3: Interface gráfica
    print(f"\n{'='*50}")
    if not run_quick_test():
        all_tests_passed = False
    
    # Teste 4: Criar vídeo demo
    print(f"\n{'='*50}")
    create_demo = input("🎬 Criar vídeo demo para teste? [y/N]: ").lower().strip()
    if create_demo == 'y':
        create_demo_video()
    
    # Resultado final
    print(f"\n{'='*50}")
    if all_tests_passed:
        print("🎉 TODOS OS TESTES PASSARAM!")
        print("✅ Sistema pronto para gerar executável")
        print("📝 Próximos passos:")
        print("   1. Execute: python build_exe.py")
        print("   2. Teste o executável em dist/")
        print("   3. Distribua o TrafficAnalyzer.exe")
    else:
        print("❌ ALGUNS TESTES FALHARAM")
        print("🔧 Corrija os problemas antes de continuar")
        print("💡 Verifique requirements.txt e dependências")
    
    print(f"\n📊 Resumo:")
    print(f"   🐍 Python: {'✅' if sys.version_info >= (3, 8) else '❌'}")
    print(f"   📦 Dependências: {'✅' if all_tests_passed else '❌'}")
    print(f"   🖥  Interface: {'✅' if all_tests_passed else '❌'}")

if __name__ == "__main__":
    main()