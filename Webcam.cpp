#include <opencv2/opencv.hpp>
#include <iostream>
using namespace cv;
using namespace std;

int main() {
    cout << "Starting program...\n";

    VideoCapture cap(0);
    cout << "Webcam opened successfully.\n";

    Mat img,imgblur,imgline,imgdia;
    cout << "Press ESC to exit\n";

    while (true) {
        bool ok = cap.read(img);
        if (!ok || img.empty()) {
            cerr << "Error: Blank frame\n";
            break;
        }
        Mat kernel = getStructuringElement(MORPH_RECT, Size(3,3));
        Canny(img,imgline,25,75);
        imshow("webcam", imgline);

        int key = waitKey(1);
        if (key == 27) { // ESC
            cout << "ESC pressed, exiting\n";
            break;
        }
    }

    cap.release();
    destroyAllWindows();
    cout << "Program ended\n";
    return 0;
}
