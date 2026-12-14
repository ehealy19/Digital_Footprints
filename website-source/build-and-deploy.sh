# WRemove any existing build of the website by deleting the _site directory and all its contents.
rm -rf ../docs

# Render the website using the quarto render command.
quarto render

# Search for and delete all .DS_Store files that may have been created.
cd ../docs
rm *.DS_Store
cd ..

# Using for loops and the find command, Set the correct permissions for all files and directories within the _site directory:
    # For files, set the permissions to 644, which allows the owner to read and write, and others to read.
    # For directories, set the permissions to 755, which allows the owner to read, write, and execute, while others can read and execute.
    # Use the chmod command to change permissions for both files and directories within the _site folder.
# Set file permissions to 644 (owner can read/write, others can read)
for file in $(find docs -type f); do
  chmod 644 $file
done

# Set directory permissions to 755 (owner can read/write/execute, others can read/execute)
for dir in $(find docs -type d); do
  chmod 755 $dir
done

# Decide whether to push the website to your Georgetown University (GU) domains folder.
printf 'Would you like to sync with the GU domains folder: (y/n)?'
read answer

if [ "$answer" != "${answer#[Yy]}" ] ;then 
    # Push the website using the rsync command
    rsync -alvr --delete docs/* samyuvak@gtown3.reclaimhosting.com:public_html/dsan_6000
    # TODO: Ensure that any files no longer in the local _site folder are deleted from the remote server.
    

else
    echo NOT SYNCING TO Georgetown domains!
fi
