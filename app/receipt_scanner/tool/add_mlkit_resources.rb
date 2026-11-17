# Adds what ML Kit text recognition needs on iOS when it comes through Swift Package Manager
# (google-mlkit-swiftpm README, steps 1 and 2), which the Flutter plugin does not do by itself:
#   1. Other Linker Flags -ObjC and -all_load on the Runner target;
#   2. LatinOCRResources.bundle (the OCR model) in Runner's Copy Bundle Resources.
# Without 2 the app throws MLKTextRecognizerInternalErrorCreationFailure "Invalid model path." on the first scan.
#
# Usage, from app/receipt_scanner, after copying the bundle to ios/Runner/MLKitResources/:
#   GEM_HOME=/opt/homebrew/Cellar/cocoapods/<version>/libexec /opt/homebrew/opt/ruby/bin/ruby tool/add_mlkit_resources.rb
require 'xcodeproj'

project = Xcodeproj::Project.open('ios/Runner.xcodeproj')
target = project.targets.find { |t| t.name == 'Runner' } or abort 'no Runner target'

target.build_configurations.each do |config|
  flags = Array(config.build_settings['OTHER_LDFLAGS'] || ['$(inherited)'])
  flags = flags.flat_map { |f| f.split(' ') }
  %w[$(inherited) -ObjC -all_load].each { |f| flags << f unless flags.include?(f) }
  config.build_settings['OTHER_LDFLAGS'] = flags
  puts "#{config.name}: OTHER_LDFLAGS = #{flags.join(' ')}"
end

group = project.main_group.find_subpath('Runner', false) or abort 'no Runner group'
path = 'MLKitResources/LatinOCRResources.bundle'
ref = group.files.find { |f| f.path == path } || group.new_reference(path)
unless target.resources_build_phase.files_references.include?(ref)
  target.resources_build_phase.add_file_reference(ref)
end
puts "resources: #{target.resources_build_phase.files_references.map(&:path).join(', ')}"
project.save
