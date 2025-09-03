import subprocess
import sys
import os
import shutil

def build_exe():
    """Script para gerar o executável do Traffic Analyzer"""
    
    print("🔧 CONSTRUINDO TRAFFIC ANALYZER EXECUTÁVEL (MODO PASTA)")
    print("="*50)

    main_script_name = "traffic_analyzer_desktop.py" # <-- Verifique se este é o nome do seu arquivo principal

    # Verificar se o arquivo principal existe antes de continuar
    if not os.path.exists(main_script_name):
        print(f"❌ ERRO CRÍTICO: O arquivo principal '{main_script_name}' não foi encontrado.")
        print("Por favor, renomeie seu script ou ajuste a variável 'main_script_name' neste build.")
        return False
        
    # Verificar se PyInstaller está instalado
    try:
        import PyInstaller
        print("✅ PyInstaller encontrado")
    except ImportError:
        print("❌ PyInstaller não encontrado. Instalando...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pyinstaller"])
    
    # Limpar builds anteriores
    for folder in ["build", "dist"]:
        if os.path.exists(folder):
            print(f"🧹 Limpando pasta anterior: '{folder}'...")
            shutil.rmtree(folder)
    
    # Criar diretório de recursos se não existir
    resources_dir = "resources"
    if not os.path.exists(resources_dir):
        os.makedirs(resources_dir)
        print(f"📁 Pasta '{resources_dir}' criada.")
    
    print("🚀 Gerando executável... (Isso pode levar alguns minutos)")
    
    # Comando PyInstaller com todas as correções
    cmd = [
        "pyinstaller",
        "--onedir",                                 # <-- ALTERAÇÃO AQUI: Cria uma pasta com todos os arquivos
        "--windowed",                               # Sem console de terminal
        "--name=TrafficAnalyzer",                   # Nome do executável final
        f"--icon={os.path.join(resources_dir, 'icon.ico')}", # Ícone (opcional)
        
        # --- Imports Ocultos e Coleta de Dados ---
        "--hidden-import=ultralytics",
        "--hidden-import=torch",
        "--hidden-import=torchvision",
        "--hidden-import=pandas",
        "--hidden-import=customtkinter",
        
        # --- Coleta de Dados Melhorada ---
        "--collect-data=ultralytics",               # Forma moderna de incluir dados do YOLO
        
        main_script_name                            # O arquivo de entrada
    ]
    
    # Remover argumento do ícone se o arquivo não existir
    if not os.path.exists(os.path.join(resources_dir, 'icon.ico')):
        print("⚠️ Aviso: Ícone 'resources/icon.ico' não encontrado. O executável será criado sem ícone.")
        cmd.pop(4) # Remove o argumento --icon da lista
    
    try:
        # Executa o comando PyInstaller
        subprocess.run(cmd, check=True, capture_output=True, text=True, encoding='utf-8')
        print("\n✅ Pasta de distribuição gerada com sucesso!")
        
        exe_path = os.path.join("dist", "TrafficAnalyzer", "TrafficAnalyzer.exe")
        if os.path.exists(exe_path):
            print(f"📁 Local: {os.path.abspath(exe_path)}")
        
    except subprocess.CalledProcessError as e:
        print("\n❌ Erro ao gerar executável:")
        print("----------------- SAÍDA DO PYINSTALLER -----------------")
        print(e.stdout) # Mostra a saída padrão para mais contexto
        print(e.stderr) # Mostra a saída de erro detalhada
        print("---------------------------------------------------------")
        return False
    
    # Criar README para distribuição
    create_readme()
    
    print("\n🎉 BUILD CONCLUÍDO!")
    print("📦 Arquivos na pasta 'dist/TrafficAnalyzer/':")
    
    return True

def create_readme():
    """Cria arquivo README.txt para a pasta de distribuição"""
    readme_content = """# Traffic Analyzer Pro - Direcional

## Como Usar:

1.  Para executar o programa, abra esta pasta e clique duas vezes no arquivo `TrafficAnalyzer.exe`.
2.  Use o botão "📤 Carregar Vídeo" para selecionar um arquivo de vídeo.
3.  Desenhe pelo menos duas linhas virtuais na tela de pré-visualização.
4.  Clique em "▶️ Começar" para iniciar a análise.
5.  Ao final, os resultados podem ser salvos com o botão "💾 Download".

## Para Distribuir:
- Você deve compactar (criar um .zip) de TODA esta pasta (`TrafficAnalyzer`) e enviar o arquivo .zip para outras pessoas.

## Resultados Gerados:
-   `directional_report.csv`
-   `line_statistics.csv`

Desenvolvido com Python, OpenCV, YOLOv8 e CustomTkinter.
"""
    
    readme_path = os.path.join("dist", "TrafficAnalyzer", "README.txt")
    if os.path.exists(os.path.dirname(readme_path)):
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(readme_content)
        print("📝 README.txt criado na pasta de distribuição.")

if __name__ == "__main__":
    build_exe()