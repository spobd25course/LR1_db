import sys
import logging
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QFileDialog, QTabWidget, QTextEdit, QLabel,
    QComboBox, QMessageBox, QTableWidgetItem, QGroupBox, QTableWidget
)
from PyQt6.QtCore import Qt

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure




#логирование
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)



#матплотлиб графики
class MplCanvas(FigureCanvas):
    def __init__(self, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)



#главное окно
class DataVizApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Дата-визуализатор")
        self.resize(1200, 800)

        self.df: pd.DataFrame | None = None
        self.corr_plotted = False

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout(main_widget)

        load_btn = QPushButton("Загрузить датасет (CSV)")
        load_btn.clicked.connect(self.load_dataset)
        main_layout.addWidget(load_btn)

        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(self.on_tab_changed)
        main_layout.addWidget(self.tabs)

        self.init_tab_statistics()
        self.init_tab_correlation()
        self.init_tab_heatmap()
        self.init_tab_lineplot()
        self.init_tab_logs()



#статистика
    def init_tab_statistics(self):
        self.tab_stats = QWidget()
        layout = QVBoxLayout(self.tab_stats)

        self.num_group = QGroupBox("Числовые признаки")
        self.cat_group = QGroupBox("Категориальные признаки")

        self.num_table = QTableWidget()
        self.cat_table = QTableWidget()

        num_layout = QVBoxLayout()
        num_layout.addWidget(self.num_table)
        self.num_group.setLayout(num_layout)

        cat_layout = QVBoxLayout()
        cat_layout.addWidget(self.cat_table)
        self.cat_group.setLayout(cat_layout)

        layout.addWidget(self.num_group)
        layout.addWidget(self.cat_group)

        self.tabs.addTab(self.tab_stats, "Статистика")

    def fill_table(self, table: QTableWidget, df: pd.DataFrame):
        table.clear()

        table.setRowCount(df.shape[0])
        table.setColumnCount(df.shape[1] + 1)

        table.setHorizontalHeaderLabels(["Метрика"] + list(df.columns))

        for row_idx, row_name in enumerate(df.index):
            table.setItem(row_idx, 0, QTableWidgetItem(str(row_name)))

            for col_idx, value in enumerate(df.loc[row_name]):
                table.setItem(
                    row_idx,
                    col_idx + 1,
                    QTableWidgetItem(str(round(value, 3)) if isinstance(value, float) else str(value))
                )

        table.resizeColumnsToContents()

    #корреляции
    def init_tab_correlation(self):
        self.tab_corr = QWidget()
        layout = QVBoxLayout(self.tab_corr)

        label = QLabel("корреляционные графики")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(label)

        self.tabs.addTab(self.tab_corr, "Корреляции")


#тепловая карта
    def init_tab_heatmap(self):
        self.tab_heat = QWidget()
        layout = QVBoxLayout(self.tab_heat)

        self.heat_canvas = MplCanvas()
        layout.addWidget(self.heat_canvas)

        self.tabs.addTab(self.tab_heat, "Тепловая карта")



#линейные графики
    def init_tab_lineplot(self):
        self.tab_line = QWidget()
        layout = QVBoxLayout(self.tab_line)

        top = QHBoxLayout()
        top.addWidget(QLabel("Числовой столбец:"))

        self.column_selector = QComboBox()
        top.addWidget(self.column_selector)

        btn = QPushButton("Построить график")
        btn.clicked.connect(self.plot_line)
        top.addWidget(btn)

        layout.addLayout(top)

        self.line_canvas = MplCanvas()
        layout.addWidget(self.line_canvas)

        self.tabs.addTab(self.tab_line, "Линейный график")



#логи
    def init_tab_logs(self):
        self.tab_logs = QWidget()
        layout = QVBoxLayout(self.tab_logs)

        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        layout.addWidget(self.log_view)

        self.tabs.addTab(self.tab_logs, "Ход работы")


#лог
    def log(self, message: str):
        logger.info(message)
        self.log_view.append(message)


#загрузка датасета
    def load_dataset(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите CSV файл")
        if not path:
            return

        try:
            self.df = pd.read_csv(path)
            self.corr_plotted = False
            self.log(f"Загружен датасет: {path}")
            self.update_statistics()
            self.update_column_selector()
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", str(e))


#обновление статистики
    def update_statistics(self):
        if self.df is None:
            return

        num_df = self.df.select_dtypes(include="number")
        cat_df = self.df.select_dtypes(exclude="number")

        if not num_df.empty:
            num_desc = num_df.describe()
            self.fill_table(self.num_table, num_desc)

        if not cat_df.empty:
            cat_desc = cat_df.describe()
            self.fill_table(self.cat_table, cat_desc)

        self.log("Обновлена статистика (табличный вид)")

    # переключение
    def on_tab_changed(self, index: int):
        if self.df is None:
            return

        widget = self.tabs.widget(index)

        if widget == self.tab_corr and not self.corr_plotted:
            self.plot_seaborn_pairplot()

        elif widget == self.tab_heat:
            self.plot_heatmap()


#корреляционные графики
    def plot_seaborn_pairplot(self):
        num_df = self.df.select_dtypes(include="number")

        if num_df.shape[1] < 2:
            QMessageBox.warning(
                self,
                "Недостаточно данных",
                "Для корреляции нужно минимум 2 числовых столбца"
            )
            return

        sns.pairplot(num_df)
        plt.show()

        self.corr_plotted = True
        self.log("Открыто окно корреляций")


#тепловая карта
    def plot_heatmap(self):
        self.heat_canvas.ax.clear()

        corr = self.df.select_dtypes(include="number").corr()
        sns.heatmap(
            corr,
            ax=self.heat_canvas.ax,
            annot=True,
            cmap="coolwarm",
            fmt=".2f"
        )

        self.heat_canvas.draw()
        self.log("Построена тепловая карта")


#линейные графики
    def update_column_selector(self):
        self.column_selector.clear()
        self.column_selector.addItems(
            self.df.select_dtypes(include="number").columns
        )

    def plot_line(self):
        col = self.column_selector.currentText()
        self.line_canvas.ax.clear()
        self.line_canvas.ax.plot(self.df[col])
        self.line_canvas.ax.set_title(col)
        self.line_canvas.draw()
        self.log(f"Построен линейный график: {col}")


# запуск
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DataVizApp()
    window.show()
    sys.exit(app.exec())
