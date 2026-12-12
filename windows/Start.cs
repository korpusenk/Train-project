using System;
using System.IO;
using System.Diagnostics;
using System.Windows.Forms;

class TrainDemo {
    [STAThread]
    static void Main() {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        try {
            var info = new ProcessStartInfo(Path.Combine(root, "runtime", "pythonw.exe"),
                "-E -s -B -X utf8 windows/launch.pyw");
            info.WorkingDirectory = root;
            info.UseShellExecute = false;
            Process.Start(info);
        } catch (Exception ex) {
            MessageBox.Show("Extract the entire ZIP before starting.\n" + ex.Message, "Train project");
        }
    }
}
