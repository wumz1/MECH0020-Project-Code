try
    import imageProcessing.* 
catch
end

if ~exist('image_folders', 'var') || isempty(image_folders)
    image_folders = {'C:\Users\User\Downloads\CC_resized'};
end
if ischar(image_folders) || isstring(image_folders)
    image_folders = {char(image_folders)};
end

if ~exist('camera_params_mat', 'var') || isempty(camera_params_mat)
    camera_params_mat = 'C:\Users\User\Documents\MATLAB\camera calibration code\cameraParams.mat';
end

if ~exist('output_subfolder', 'var') || isempty(output_subfolder)
    output_subfolder = 'Processed';
end

if ~exist('output_suffix', 'var') || isempty(output_suffix)
    output_suffix = '_processed';
end

if ~exist('extensions', 'var') || isempty(extensions)
    extensions = {'*.jpg', '*.jpeg', '*.png'};
end

if ~exist('undistort_output_view', 'var') || isempty(undistort_output_view)
    undistort_output_view = 'same';
end

if ~exist('do_undistort', 'var') || isempty(do_undistort)
    do_undistort = true;
end
if ~exist('do_sharpen', 'var') || isempty(do_sharpen)
    do_sharpen = true;
end

% -------- Load calibration params --------
s = load(camera_params_mat);
cameraParams = [];
fields = fieldnames(s);
for k = 1:numel(fields)
    v = s.(fields{k});
    if isa(v, 'cameraParameters')
        cameraParams = v;
        break;
    end
end
if isempty(cameraParams)
    error('No cameraParameters object found in: %s', camera_params_mat);
end

% -------- Process folders --------
for folder_i = 1:numel(image_folders)
    image_folder = image_folders{folder_i};

    if ~exist(image_folder, 'dir')
        error('Image folder does not exist: %s', image_folder);
    end

    outsf = char(output_subfolder);
    is_abs = ~isempty(regexp(outsf, '^[A-Za-z]:[\\/]', 'once')) || startsWith(outsf, '\\\\') || startsWith(outsf, '/');
    if is_abs
        output_folder = outsf;
    else
        output_folder = fullfile(image_folder, outsf);
    end
    if ~exist(output_folder, 'dir')
        mkdir(output_folder);
    end

    filenames = [];
    for ext_i = 1:numel(extensions)
        % Collect all supported image formats into one processing list.
        filenames = [filenames; dir(fullfile(image_folder, extensions{ext_i}))]; %#ok<AGROW>
    end
    total_images = numel(filenames);
    fprintf('Folder %d/%d: %s (%d images)\n', folder_i, numel(image_folders), image_folder, total_images);

    % Loop through each image
    for n = 1:total_images
        f = fullfile(image_folder, filenames(n).name);
        our_image = imread(f);

        if do_undistort

            img = our_image;
            rotated_for_intrinsics = false;
            intr_sz = cameraParams.Intrinsics.ImageSize; % [H W]
            if ~isequal(size(img, 1), intr_sz(1)) || ~isequal(size(img, 2), intr_sz(2))
                if isequal(size(img, 1), intr_sz(2)) && isequal(size(img, 2), intr_sz(1))
                    img = rot90(img, -1); % portrait->landscape for undistortImage size check
                    rotated_for_intrinsics = true;
                else
                    error('Image size (%dx%d) does not match calibration intrinsics (%dx%d).', ...
                        size(img, 1), size(img, 2), intr_sz(1), intr_sz(2));
                end
            end

            outImage = undistortImage(img, cameraParams, 'OutputView', undistort_output_view);
            if rotated_for_intrinsics
                outImage = rot90(outImage, 1); % back to original orientation
            end
        else
            outImage = our_image;
        end
        if do_sharpen
            % Sharpening improves visual corner/edge definition after undistortion.
            outImage = imsharpen(outImage);
        end

        [~, name, ext] = fileparts(filenames(n).name);
        % Preserve the source file name and add a suffix so raw images are not overwritten.
        output_filename = fullfile(output_folder, strcat(name, output_suffix, ext));
        imwrite(outImage, output_filename);

        if mod(n, 50) == 0 || n == total_images
            fprintf('  %d/%d\n', n, total_images);
        end
    end
end

